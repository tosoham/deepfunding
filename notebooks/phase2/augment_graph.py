"""Phase 2 — build the augmented 98-node graph.

Combines the 50-node juror-comparison graph (winner→loser, weight=mean
multiplier) with content-similarity edges that connect each of the 57
out-of-graph target repos to its top-K most similar in-graph repos.
Similarity is `0.6 * cos(TF-IDF(description)) + 0.4 * Jaccard(topics)`.

Output: notebooks/phase2/augmented_graph.pt — a torch_geometric Data with
x (98 × n_features, standard-scaled, median-imputed), edge_index, edge_attr,
and a stable repo-name list (data.repos).
"""

import re
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, to_undirected

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "notebooks" / "phase1"
PHASE2 = ROOT / "notebooks" / "phase2"
MERGED_DATA = ROOT / "notebooks" / "merged_data.csv"
FEATURES = PHASE1 / "features_merged.csv"
OUT = PHASE2 / "augmented_graph.pt"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")

TOP_K = 5
SIM_THRESHOLD = 0.10
SIM_WEIGHT_DESC = 0.6
SIM_WEIGHT_TOPIC = 0.4


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)

    # ── Load 98-row feature frame in the canonical row order ──
    feats = pl.read_csv(FEATURES)
    repos: list[str] = feats["repo"].to_list()
    repo_to_idx = {r: i for i, r in enumerate(repos)}
    in_graph_mask = feats["in_graph"].to_numpy()  # bool, 41 True / 57 False
    print(f"feature frame: {feats.height} rows, {len(feats.columns)} cols")
    print(f"  in_graph: {int(in_graph_mask.sum())} / out_of_graph: {int((~in_graph_mask).sum())}")

    # ── data.x: 8 base graph features (kept for backwards-compat with the
    #    retired GNN encoder pipeline; no longer consumed by the production
    #    Ridge+LGBM blend). Source: gnn_api.py:99-127.
    BASE_FEATURES = [
        "out_degree",
        "in_degree",
        "mean_log_mult_won",
        "mean_log_mult_lost",
        "num_jurors",
        "win_rate",
        "std_log_mult_won",
        "strength_of_schedule",
    ]
    enc_in = feats.select(BASE_FEATURES).cast(pl.Float64, strict=False).to_numpy().astype(float)
    enc_medians = np.nanmedian(enc_in, axis=0)
    nan_idx = np.where(np.isnan(enc_in))
    enc_in[nan_idx] = np.take(enc_medians, nan_idx[1])
    enc_scaler = StandardScaler()
    enc_in = enc_scaler.fit_transform(enc_in)
    print(f"encoder input x: shape {enc_in.shape} (8 base features, std-scaled, median-imputed for 57 out-of-graph)")

    # ── Head input: full numeric feature set (61 columns), separately standardised ──
    string_cols = {"repo", "github_resolved", "language", "license_key", "description", "topics"}
    bool_cols = {"in_graph", "indexed"}
    head_cols = [
        c for c in feats.columns
        if c not in string_cols and c not in bool_cols and feats[c].dtype != pl.Utf8
    ]
    head_arr = feats.select(head_cols).cast(pl.Float64, strict=False).to_numpy().astype(float)
    head_medians = np.nanmedian(head_arr, axis=0)
    nan_idx = np.where(np.isnan(head_arr))
    head_arr[nan_idx] = np.take(head_medians, nan_idx[1])
    head_arr = StandardScaler().fit_transform(head_arr)
    print(f"head input head_features (numeric): shape {head_arr.shape} ({len(head_cols)} features, std-scaled)")

    # NOTE: sentence-transformer description embeddings are NOT concatenated to
    # head_features (ablation showed PCA-16 added noise that hurt in-graph R²
    # by ~0.20). Instead they're used as the similarity signal for out-of-graph
    # similarity edges — a more principled use that improves graph structure.

    # ── Phase 2.6 Tier 1 ablation: novelty-vs-cohort features didn't help ──
    # Tested 11 features (desc_novelty, topic_novelty, lang_minority, license
    # one-hots, activity ratios). All Pearson correlations with originality
    # were |r| < 0.20; combined Ridge OOF R² was -0.015. Hypothesis was wrong:
    # description-uniqueness != originality. Vyper has lower desc_novelty than
    # chainlist because the cohort contains many derivative tools that
    # describe themselves like Vyper.
    #
    # Tier 2: code-level features. Loaded from notebooks/phase1/code_features.csv.
    # Pre-screened by univariate Pearson |r| with originality on the full
    # cohort: keep only the columns with |r| > 0.10 to avoid feature-dilution
    # at n=98 (12 raw columns hurt R² by 0.05 in an ablation).
    CODE_KEEP = ["closed_issues", "is_fork", "disk_usage_kb", "mentionable_users", "merged_prs"]
    # Clone-based features (Tier 2 escalation). Pre-screened via univariate
    # Pearson |r| with originality on the full cohort. Strongest signals:
    #   log1p(author_count) +0.136, author_top1_share -0.105,
    #   author_entropy +0.099, log1p(readme_size_kb) +0.099.
    # loc_total / lang_entropy / has_license_file all had |r| < 0.10 → dropped.
    CLONE_KEEP = ["author_count", "author_top1_share", "author_entropy", "readme_size_kb"]
    SIZE_LIKE_CLONE = {"loc_total", "loc_top_lang", "author_count", "commit_count", "readme_size_kb"}
    code_feat_path = ROOT / "notebooks" / "phase1" / "code_features.csv"
    if code_feat_path.exists():
        code_df = pl.read_csv(code_feat_path)
        code_df = code_df.join(
            pl.DataFrame({"repo": repos, "_order": list(range(len(repos)))}),
            on="repo", how="right"
        ).sort("_order").drop("_order")
        keep = [c for c in CODE_KEEP if c in code_df.columns]
        # log1p the size-like columns to compress outliers
        SIZE_LIKE = {"disk_usage_kb", "mentionable_users", "merged_prs", "closed_issues"}
        code_arr = code_df.select(keep).cast(pl.Float64, strict=False).to_numpy().astype(float)
        for j, c in enumerate(keep):
            if c in SIZE_LIKE:
                code_arr[:, j] = np.log1p(np.maximum(code_arr[:, j], 0.0))
        code_med = np.nanmedian(code_arr, axis=0)
        nan_idx = np.where(np.isnan(code_arr))
        code_arr[nan_idx] = np.take(code_med, nan_idx[1])
        code_arr = StandardScaler().fit_transform(code_arr)
        head_arr = np.concatenate([head_arr, code_arr], axis=1)
        head_cols = head_cols + [f"{c}_log" if c in SIZE_LIKE else c for c in keep]
        print(f"head input head_features (+code top-{len(keep)}): shape {head_arr.shape} ({len(head_cols)} features) | kept: {keep}")
    else:
        print(f"  NOTE: {code_feat_path.name} not yet built — running without code-level features")

    # Clone-based features (Tier 2 escalation)
    clone_feat_path = ROOT / "notebooks" / "phase1" / "clone_features.csv"
    if clone_feat_path.exists():
        clone_df = pl.read_csv(clone_feat_path)
        clone_df = clone_df.join(
            pl.DataFrame({"repo": repos, "_order": list(range(len(repos)))}),
            on="repo", how="right"
        ).sort("_order").drop("_order")
        keep = [c for c in CLONE_KEEP if c in clone_df.columns]
        clone_arr = clone_df.select(keep).cast(pl.Float64, strict=False).to_numpy().astype(float)
        for j, c in enumerate(keep):
            if c in SIZE_LIKE_CLONE:
                clone_arr[:, j] = np.log1p(np.maximum(clone_arr[:, j], 0.0))
        clone_med = np.nanmedian(clone_arr, axis=0)
        nan_idx = np.where(np.isnan(clone_arr))
        clone_arr[nan_idx] = np.take(clone_med, nan_idx[1])
        clone_arr = StandardScaler().fit_transform(clone_arr)
        head_arr = np.concatenate([head_arr, clone_arr], axis=1)
        head_cols = head_cols + [f"{c}_log" if c in SIZE_LIKE_CLONE else c for c in keep]
        print(f"head input head_features (+clone): shape {head_arr.shape} ({len(head_cols)} features) | kept: {keep}")
    else:
        print(f"  NOTE: {clone_feat_path.name} not yet built — running without clone-based features")

    # ── Juror edges (winner→loser, weight=mean multiplier) ──
    df = pl.read_csv(MERGED_DATA)
    df = (
        df.with_columns(
            [
                pl.col("repo_a").map_elements(to_owner_repo, return_dtype=pl.Utf8),
                pl.col("repo_b").map_elements(to_owner_repo, return_dtype=pl.Utf8),
                pl.col("multiplier").cast(pl.Float64),
                pl.col("choice").cast(pl.Int64),
            ]
        )
        .filter(pl.col("repo_a") != pl.col("repo_b"))
        .filter(pl.col("repo_a").is_not_null() & pl.col("repo_b").is_not_null())
        .with_columns(
            [
                pl.when(pl.col("choice") == 1).then(pl.col("repo_a")).otherwise(pl.col("repo_b")).alias("winner"),
                pl.when(pl.col("choice") == 1).then(pl.col("repo_b")).otherwise(pl.col("repo_a")).alias("loser"),
            ]
        )
    )

    juror_src: list[int] = []
    juror_dst: list[int] = []
    juror_w: list[float] = []
    # Aggregate edge weight = mean of log1p(multiplier). Log compression is critical:
    # raw multipliers include outliers (e.g. juror enters 999 for an "infinitely
    # better" repo) that would otherwise dominate every other edge after minmax
    # normalisation.
    edge_agg = df.group_by(["winner", "loser"]).agg(
        pl.col("multiplier").log1p().mean().alias("weight")
    )
    juror_edges_count = 0
    juror_edges_skipped = 0
    for row in edge_agg.iter_rows(named=True):
        w_idx = repo_to_idx.get(row["winner"])
        l_idx = repo_to_idx.get(row["loser"])
        if w_idx is None or l_idx is None:
            juror_edges_skipped += 1
            continue
        juror_src.append(w_idx)
        juror_dst.append(l_idx)
        juror_w.append(float(row["weight"]))
        juror_edges_count += 1
    print(f"juror edges: {juror_edges_count} kept, {juror_edges_skipped} skipped (winner/loser not in target set)")

    # ── Content similarity for 57 out-of-graph repos → top-K in-graph neighbours ──
    descriptions = feats["description"].to_list()
    topics_lists = feats["topics"].to_list()

    # Description similarity uses TF-IDF n-grams. An ablation with raw
    # sentence-transformer cosine showed it produces denser top-K neighbours
    # (mean 4.7 edges/out vs TF-IDF's 2.5) which over-smooths out-of-graph
    # embeddings — TF-IDF's selectivity here is a feature, not a bug.
    tfidf_input: list[str] = [
        ((desc or "") + " " + (tops.replace("|", " ") if isinstance(tops, str) else ""))
        for desc, tops in zip(descriptions, topics_lists)
    ]
    vectoriser = TfidfVectorizer(
        max_features=2000, ngram_range=(1, 2), min_df=1, stop_words="english", lowercase=True
    )
    tfidf_mat = vectoriser.fit_transform(tfidf_input)
    desc_sim = cosine_similarity(tfidf_mat)

    topic_sets: list[set[str]] = [
        set(t.split("|")) if isinstance(t, str) and t.strip() else set()
        for t in topics_lists
    ]

    sim_src: list[int] = []
    sim_dst: list[int] = []
    sim_w: list[float] = []
    in_graph_idxs = np.where(in_graph_mask)[0]
    out_idxs = np.where(~in_graph_mask)[0]

    edges_added_per_out: list[int] = []
    for u in out_idxs:
        scored: list[tuple[int, float]] = []
        for v in in_graph_idxs:
            d = float(desc_sim[u, v])
            j = jaccard(topic_sets[u], topic_sets[v])
            s = SIM_WEIGHT_DESC * d + SIM_WEIGHT_TOPIC * j
            if s >= SIM_THRESHOLD:
                scored.append((int(v), s))
        scored.sort(key=lambda t: -t[1])
        scored = scored[:TOP_K]
        # If thresholding wiped everything out, force at least 1 edge to the strongest in-graph match
        if not scored:
            best_v = int(in_graph_idxs[np.argmax(SIM_WEIGHT_DESC * desc_sim[u, in_graph_idxs])])
            best_s = SIM_WEIGHT_DESC * float(desc_sim[u, best_v])
            scored = [(best_v, max(best_s, 0.01))]
        for v, s in scored:
            sim_src.append(int(u))
            sim_dst.append(v)
            sim_w.append(s)
        edges_added_per_out.append(len(scored))

    print(
        f"similarity edges: {len(sim_src)} added across {len(out_idxs)} out-of-graph repos "
        f"(min={min(edges_added_per_out) if edges_added_per_out else 0}, "
        f"max={max(edges_added_per_out) if edges_added_per_out else 0}, "
        f"mean={np.mean(edges_added_per_out) if edges_added_per_out else 0:.1f})"
    )

    # ── Combine + undirected + self-loops (matches gnn_api.py:147-148) ──
    # Normalize each edge family to ~[0, 1] BEFORE concatenation so that
    # juror multipliers (range ~1-5) and similarity scores (range ~0.1-0.6)
    # don't make GATv2's attention saturate on the larger family. Without this
    # rescaling, the encoder under-attends to similarity edges and the 57
    # out-of-graph repos receive systematically weaker embeddings.
    juror_w_arr = np.array(juror_w, dtype=float)
    sim_w_arr = np.array(sim_w, dtype=float)
    if len(juror_w_arr) > 0:
        jw_max = float(juror_w_arr.max()) if juror_w_arr.max() > 0 else 1.0
        juror_w_norm = (juror_w_arr / jw_max).tolist()
    else:
        juror_w_norm = []
    if len(sim_w_arr) > 0:
        sw_max = float(sim_w_arr.max()) if sim_w_arr.max() > 0 else 1.0
        sim_w_norm = (sim_w_arr / sw_max).tolist()
    else:
        sim_w_norm = []
    print(f"edge weight scales — juror: max={juror_w_arr.max():.3f} (normalised to 1.0), "
          f"sim: max={sim_w_arr.max():.3f} (normalised to 1.0)")
    src = juror_src + sim_src
    dst = juror_dst + sim_dst
    weights = juror_w_norm + sim_w_norm
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float).unsqueeze(1)

    edge_index, edge_attr = to_undirected(edge_index, edge_attr, num_nodes=98, reduce="mean")
    edge_index, edge_attr = add_self_loops(edge_index, edge_attr, fill_value=0.1, num_nodes=98)

    x = torch.tensor(enc_in, dtype=torch.float)
    head_features = torch.tensor(head_arr, dtype=torch.float)
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=98,
    )
    data.head_features = head_features
    data.repos = repos
    data.in_graph = torch.tensor(in_graph_mask.astype(bool))
    data.encoder_feature_names = BASE_FEATURES
    data.head_feature_names = head_cols

    torch.save(data, OUT)
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    print(f"  num_nodes: {data.num_nodes}")
    print(f"  num_edges: {data.num_edges} (incl. self-loops, undirected)")
    print(f"  encoder feature dim (data.x): {x.shape[1]}")
    print(f"  head feature dim (data.head_features): {head_features.shape[1]}")


if __name__ == "__main__":
    main()
