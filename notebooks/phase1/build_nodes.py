"""Phase 1 — synthetic node features.

Reads notebooks/merged_data.csv, builds the directed weighted juror-comparison
graph, computes per-repo features (the synthetic replacement for GitHub API
node metadata), and writes notebooks/phase1/nodes.csv.

Feature definitions follow gnn_api.py:99-127. PageRank uses the aggregated
graph (one edge per winner→loser pair, weight = mean multiplier), matching
notebooks/dependency_graph_generator.py.
"""

import re
from pathlib import Path

import networkx as nx
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "notebooks" / "merged_data.csv"
OUT_DIR = ROOT / "notebooks" / "phase1"
OUT = OUT_DIR / "nodes.csv"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def minmax(series: pl.Series) -> pl.Series:
    lo, hi = series.min(), series.max()
    rng = hi - lo if hi is not None and hi > lo else 1.0
    return (series - lo) / rng


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(SRC)
    print(f"loaded {df.height} rows from {SRC.relative_to(ROOT)}")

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
    )

    df = df.with_columns(
        [
            pl.when(pl.col("choice") == 1)
            .then(pl.col("repo_a"))
            .otherwise(pl.col("repo_b"))
            .alias("winner"),
            pl.when(pl.col("choice") == 1)
            .then(pl.col("repo_b"))
            .otherwise(pl.col("repo_a"))
            .alias("loser"),
            pl.col("multiplier").log1p().alias("log_mult"),
        ]
    )

    all_repos = sorted(set(df["winner"].to_list()) | set(df["loser"].to_list()))
    print(f"unique repos: {len(all_repos)}")

    wins = (
        df.group_by("winner")
        .agg(
            [
                pl.len().alias("out_degree"),
                pl.col("log_mult").mean().alias("mean_log_mult_won"),
                pl.col("log_mult").std().alias("std_log_mult_won"),
            ]
        )
        .rename({"winner": "repo"})
    )
    losses = (
        df.group_by("loser")
        .agg(
            [
                pl.len().alias("in_degree"),
                pl.col("log_mult").mean().alias("mean_log_mult_lost"),
            ]
        )
        .rename({"loser": "repo"})
    )
    jurors = (
        pl.concat(
            [
                df.select(pl.col("repo_a").alias("repo"), pl.col("juror")),
                df.select(pl.col("repo_b").alias("repo"), pl.col("juror")),
            ]
        )
        .group_by("repo")
        .agg(pl.col("juror").n_unique().alias("num_jurors"))
    )

    base = (
        pl.DataFrame({"repo": all_repos})
        .join(wins, on="repo", how="left")
        .join(losses, on="repo", how="left")
        .join(jurors, on="repo", how="left")
        .with_columns(
            [
                pl.col("out_degree").fill_null(0),
                pl.col("in_degree").fill_null(0),
                pl.col("mean_log_mult_won").fill_null(0.0),
                pl.col("mean_log_mult_lost").fill_null(0.0),
                pl.col("std_log_mult_won").fill_null(0.0),
                pl.col("num_jurors").fill_null(0),
            ]
        )
        .with_columns(
            pl.when(pl.col("out_degree") + pl.col("in_degree") > 0)
            .then(pl.col("out_degree") / (pl.col("out_degree") + pl.col("in_degree")))
            .otherwise(0.5)
            .alias("win_rate")
        )
    )

    out_lookup = dict(zip(base["repo"].to_list(), base["out_degree"].to_list()))
    losers_to_winners = (
        df.group_by("loser").agg(pl.col("winner").unique().alias("opps")).to_dict(as_series=False)
    )
    opp_map = dict(zip(losers_to_winners["loser"], losers_to_winners["opps"]))
    sos = [
        float(np.mean([out_lookup.get(o, 0) for o in opp_map[repo]])) if repo in opp_map else 0.0
        for repo in base["repo"].to_list()
    ]
    base = base.with_columns(pl.Series("strength_of_schedule", sos))

    edge_agg = df.group_by(["winner", "loser"]).agg(pl.col("multiplier").mean().alias("weight"))
    G = nx.DiGraph()
    G.add_nodes_from(all_repos)
    for row in edge_agg.iter_rows(named=True):
        G.add_edge(row["winner"], row["loser"], weight=row["weight"])

    pr = nx.pagerank(G, alpha=0.85, weight="weight")
    btw = nx.betweenness_centrality(G, weight="weight", normalized=True)

    # Eigenvector centrality on the undirected projection of the largest WCC,
    # iterative method (numpy method is sensitive to disconnected components).
    G_und = G.to_undirected()
    eig: dict[str, float] = {n: 0.0 for n in G.nodes()}
    if G_und.number_of_nodes() > 0:
        wccs = list(nx.connected_components(G_und))
        largest = max(wccs, key=len)
        sub = G_und.subgraph(largest).copy()
        try:
            sub_eig = nx.eigenvector_centrality(sub, weight="weight", max_iter=2000, tol=1e-4)
            eig.update(sub_eig)
        except (nx.PowerIterationFailedConvergence, nx.NetworkXException):
            try:
                sub_eig = nx.eigenvector_centrality_numpy(sub, weight="weight")
                eig.update(sub_eig)
            except Exception:
                pass

    clust = nx.clustering(G_und, weight="weight")

    edge_mult_mean: dict[str, float] = {}
    edge_mult_std: dict[str, float] = {}
    edge_mult_max: dict[str, float] = {}
    for n in G.nodes():
        weights = [d["weight"] for _, _, d in G.in_edges(n, data=True)] + [
            d["weight"] for _, _, d in G.out_edges(n, data=True)
        ]
        if weights:
            edge_mult_mean[n] = float(np.mean(weights))
            edge_mult_std[n] = float(np.std(weights))
            edge_mult_max[n] = float(np.max(weights))
        else:
            edge_mult_mean[n] = edge_mult_std[n] = edge_mult_max[n] = 0.0

    repos_list = base["repo"].to_list()
    base = base.with_columns(
        [
            pl.Series("pagerank", [pr.get(r, 0.0) for r in repos_list]),
            pl.Series("betweenness", [btw.get(r, 0.0) for r in repos_list]),
            pl.Series("eigenvector_centrality", [eig.get(r, 0.0) for r in repos_list]),
            pl.Series("clustering_coef", [clust.get(r, 0.0) for r in repos_list]),
            pl.Series("edge_mult_mean", [edge_mult_mean.get(r, 0.0) for r in repos_list]),
            pl.Series("edge_mult_std", [edge_mult_std.get(r, 0.0) for r in repos_list]),
            pl.Series("edge_mult_max", [edge_mult_max.get(r, 0.0) for r in repos_list]),
        ]
    )

    base = base.with_columns(
        [
            minmax(base["pagerank"]).alias("pagerank_norm"),
            minmax(base["out_degree"].cast(pl.Float64)).alias("outdegree_norm"),
            minmax(base["num_jurors"].cast(pl.Float64)).alias("num_jurors_norm"),
            minmax(base["betweenness"]).alias("betweenness_norm"),
            minmax(base["eigenvector_centrality"]).alias("eigenvector_norm"),
        ]
    )

    cols = [
        "repo",
        "out_degree",
        "in_degree",
        "num_jurors",
        "mean_log_mult_won",
        "mean_log_mult_lost",
        "std_log_mult_won",
        "win_rate",
        "strength_of_schedule",
        "pagerank",
        "pagerank_norm",
        "outdegree_norm",
        "num_jurors_norm",
        "betweenness",
        "betweenness_norm",
        "eigenvector_centrality",
        "eigenvector_norm",
        "clustering_coef",
        "edge_mult_mean",
        "edge_mult_std",
        "edge_mult_max",
    ]
    base = base.select(cols).sort("pagerank", descending=True)
    base.write_csv(OUT)
    print(f"wrote {base.height} rows -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
