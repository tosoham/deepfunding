"""Phase 2 — train the originality head with stratified 5-fold CV by `in_graph`.

Loads the frozen GraphSAGE encoder from train_encoder.py and the augmented
98-node graph from augment_graph.py. Trains a small MLP head on the 98 real
originality labels in originality-predictions.csv with KL-primary loss
(MSE auxiliary at λ=0.3). Reports three R² numbers per fold: overall,
in-graph subset, out-of-graph subset.

The user's diagnostic: if r2_in - r2_out > 0.15 the head is over-fitting
the 41 in-graph repos and pretending to know the 57 out-of-graph ones.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

# Reuse the same encoder class from train_encoder.py
from train_encoder import GraphSAGEEncoder

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "notebooks" / "phase2"
GRAPH = PHASE2 / "augmented_graph.pt"
ENCODER = PHASE2 / "encoder_base.pt"
ORIG_CSV = ROOT / "originality-predictions.csv"
OUT_REPORT = PHASE2 / "training_report.md"
OUT_PRED = PHASE2 / "cv_predictions.csv"
OUT_CURVES = PHASE2 / "training_curves.png"
OUT_LOG = PHASE2 / "originality_train_log.json"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
SEED = 42
N_FOLDS = 5
EPOCHS = 200
PATIENCE = 20
LR = 1e-3
WEIGHT_DECAY = 1e-3
LAMBDA_MSE = 0.3
HEAD_HIDDEN_1 = 8     # tight head — 3,553 → ~770 trainable params
HEAD_HIDDEN_2 = 0
HEAD_DROPOUT = 0.4
INNER_VAL_FRAC = 0.15  # within each train fold, hold out for early stop

LABEL_MIN = 0.22
LABEL_MAX = 0.80


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


class OriginalityHead(nn.Module):
    def __init__(self, embed_dim: int, feat_dim: int, hidden1: int = 16, hidden2: int = 0, dropout: float = 0.4):
        super().__init__()
        in_dim = embed_dim + feat_dim
        layers = [nn.Linear(in_dim, hidden1), nn.ReLU(), nn.Dropout(dropout)]
        if hidden2 > 0:
            layers.extend([nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout)])
            last = hidden2
        else:
            last = hidden1
        layers.extend([nn.Linear(last, 1), nn.Sigmoid()])
        self.net = nn.Sequential(*layers)

    def forward(self, emb: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([emb, feats], dim=-1)).squeeze(-1)


def r2_score(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    data = torch.load(GRAPH, weights_only=False)
    print(f"graph: {data.num_nodes} nodes, {data.num_edges} edges, x={tuple(data.x.shape)}, head={tuple(data.head_features.shape)}")

    # Map originality labels to the 98-row order used by the graph
    repos: list[str] = data.repos
    repo_to_idx = {r: i for i, r in enumerate(repos)}
    orig_df = pl.read_csv(ORIG_CSV).with_columns(
        pl.col("repo").map_elements(to_owner_repo, return_dtype=pl.Utf8)
    )
    label_arr = np.full(len(repos), np.nan, dtype=float)
    matched = 0
    for r, o in zip(orig_df["repo"].to_list(), orig_df["originality"].to_list()):
        if r in repo_to_idx:
            label_arr[repo_to_idx[r]] = float(o)
            matched += 1
    print(f"label rows matched: {matched}/{len(repos)}")
    if np.isnan(label_arr).any():
        unmatched = [repos[i] for i, v in enumerate(label_arr) if np.isnan(v)]
        print(f"  WARNING: unmatched repos: {unmatched[:5]}{'...' if len(unmatched) > 5 else ''}")

    in_graph_mask = data.in_graph.cpu().numpy().astype(bool)
    strata = in_graph_mask.astype(int)
    print(f"strata: in_graph={int(strata.sum())} / out_of_graph={int((1 - strata).sum())}")

    # Load + freeze encoder, run forward once to get embeddings for all 98 nodes
    encoder = GraphSAGEEncoder(in_ch=data.x.shape[1], hidden=64, out=32, layers=3, dropout=0.3).to(device)
    encoder.load_state_dict(torch.load(ENCODER, map_location=device))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    with torch.no_grad():
        embeddings = encoder(data.x.to(device), data.edge_index.to(device)).cpu().numpy()  # 98 × 32
    print(f"embeddings: shape {embeddings.shape}, mean={embeddings.mean():.3f}, std={embeddings.std():.3f}")

    head_features = data.head_features.cpu().numpy()  # 98 × 61
    feat_dim = head_features.shape[1]

    # Stratified 5-fold by in_graph
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    indices = np.arange(len(repos))
    folds: list[tuple[np.ndarray, np.ndarray]] = list(skf.split(indices, strata))

    fold_results: list[dict] = []
    oof_preds = np.full(len(repos), np.nan, dtype=float)
    fold_curves: list[dict] = []

    for fold_idx, (train_idx_full, test_idx) in enumerate(folds):
        train_idx_full = np.array(train_idx_full)
        test_idx = np.array(test_idx)
        in_graph_in_test = in_graph_mask[test_idx]
        n_in = int(in_graph_in_test.sum())
        n_out = int((~in_graph_in_test).sum())

        # Inner stratified val split for early stopping
        rng = np.random.default_rng(SEED + fold_idx)
        train_strata = strata[train_idx_full]
        val_size = max(int(len(train_idx_full) * INNER_VAL_FRAC), 6)
        val_pick = []
        for stratum_val in (0, 1):
            in_stratum = train_idx_full[train_strata == stratum_val]
            n_pick = max(int(round(val_size * (in_stratum.shape[0] / len(train_idx_full)))), 1)
            val_pick.extend(rng.choice(in_stratum, size=min(n_pick, len(in_stratum)), replace=False).tolist())
        val_idx = np.array(sorted(val_pick))
        train_idx = np.array([i for i in train_idx_full if i not in set(val_idx.tolist())])
        print(
            f"\n── fold {fold_idx + 1}/{N_FOLDS}: train n={len(train_idx)} (val n={len(val_idx)}), "
            f"test n={len(test_idx)} (in={n_in}, out={n_out}) ──"
        )

        head = OriginalityHead(
            embed_dim=embeddings.shape[1],
            feat_dim=feat_dim,
            hidden1=HEAD_HIDDEN_1,
            hidden2=HEAD_HIDDEN_2,
            dropout=HEAD_DROPOUT,
        ).to(device)
        opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-6)

        emb_t = torch.tensor(embeddings, dtype=torch.float, device=device)
        hf_t = torch.tensor(head_features, dtype=torch.float, device=device)
        y_t = torch.tensor(label_arr, dtype=torch.float, device=device)
        y_norm_train_t = y_t[train_idx] / y_t[train_idx].sum()
        y_scaled_train_t = (y_t[train_idx] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)
        y_norm_val_t = y_t[val_idx] / y_t[val_idx].sum()
        y_scaled_val_t = (y_t[val_idx] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)

        train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
        val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
        test_t = torch.tensor(test_idx, dtype=torch.long, device=device)

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0
        curve = {"train_loss": [], "val_loss": [], "test_r2_all": [],
                 "test_r2_in": [], "test_r2_out": []}

        for epoch in range(1, EPOCHS + 1):
            head.train()
            opt.zero_grad()
            raw = head(emb_t[train_t], hf_t[train_t])
            weights = F.softmax(raw, dim=0)
            L_kl = F.kl_div(weights.log().clamp(min=-15), y_norm_train_t, reduction="batchmean")
            L_mse = F.mse_loss(raw, y_scaled_train_t)
            L = L_kl + LAMBDA_MSE * L_mse
            L.backward()
            opt.step()

            head.eval()
            with torch.no_grad():
                raw_val = head(emb_t[val_t], hf_t[val_t])
                w_val = F.softmax(raw_val, dim=0)
                L_kl_v = F.kl_div(w_val.log().clamp(min=-15), y_norm_val_t, reduction="batchmean")
                L_mse_v = F.mse_loss(raw_val, y_scaled_val_t)
                val_loss = float((L_kl_v + LAMBDA_MSE * L_mse_v).item())

                raw_test = head(emb_t[test_t], hf_t[test_t]).cpu().numpy()
                pred_test = raw_test * (LABEL_MAX - LABEL_MIN) + LABEL_MIN
                y_test = label_arr[test_idx]
                r2_all = r2_score(pred_test, y_test)
                r2_in = r2_score(pred_test[in_graph_in_test], y_test[in_graph_in_test]) if n_in >= 2 else float("nan")
                r2_out = r2_score(pred_test[~in_graph_in_test], y_test[~in_graph_in_test]) if n_out >= 2 else float("nan")
            curve["train_loss"].append(float(L.item()))
            curve["val_loss"].append(val_loss)
            curve["test_r2_all"].append(r2_all)
            curve["test_r2_in"].append(r2_in)
            curve["test_r2_out"].append(r2_out)

            sched.step(val_loss)
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= PATIENCE:
                break

        head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        head.eval()
        with torch.no_grad():
            raw_test = head(emb_t[test_t], hf_t[test_t]).cpu().numpy()
        pred_test = raw_test * (LABEL_MAX - LABEL_MIN) + LABEL_MIN
        y_test = label_arr[test_idx]
        r2_all = r2_score(pred_test, y_test)
        r2_in = r2_score(pred_test[in_graph_in_test], y_test[in_graph_in_test]) if n_in >= 2 else float("nan")
        r2_out = r2_score(pred_test[~in_graph_in_test], y_test[~in_graph_in_test]) if n_out >= 2 else float("nan")

        oof_preds[test_idx] = pred_test
        fold_results.append({
            "fold": fold_idx + 1,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_in_test": n_in,
            "n_out_test": n_out,
            "r2_all": r2_all,
            "r2_in": r2_in,
            "r2_out": r2_out,
            "epochs_run": len(curve["train_loss"]),
        })
        fold_curves.append(curve)
        print(f"  best train loss: {best_val_loss:.4f}; r2_all={r2_all:+.3f}, r2_in={r2_in:+.3f}, r2_out={r2_out:+.3f}")

    # Aggregate out-of-fold metrics
    valid = ~np.isnan(oof_preds)
    y_full = label_arr[valid]
    p_full = oof_preds[valid]
    in_full = in_graph_mask[valid]
    agg_r2_all = r2_score(p_full, y_full)
    agg_r2_in = r2_score(p_full[in_full], y_full[in_full])
    agg_r2_out = r2_score(p_full[~in_full], y_full[~in_full])
    gap = agg_r2_in - agg_r2_out
    if gap < 0.05:
        gap_verdict = "✅ encoder generalises to out-of-graph 57"
    elif gap <= 0.15:
        gap_verdict = "⚠️ mild in-graph advantage (within tolerance)"
    else:
        gap_verdict = "❌ overfitting in-graph 41 — model pretending to know the 57"

    print("\n══ AGGREGATE (out-of-fold) ══")
    print(f"r2_all:  {agg_r2_all:+.3f} (n={int(valid.sum())})")
    print(f"r2_in:   {agg_r2_in:+.3f} (n={int(in_full.sum())})")
    print(f"r2_out:  {agg_r2_out:+.3f} (n={int((~in_full).sum())})")
    print(f"gap:     {gap:+.3f}  →  {gap_verdict}")

    # Predictions CSV
    pred_df = pl.DataFrame({
        "repo": repos,
        "originality_real": label_arr,
        "originality_predicted_oof": oof_preds,
        "residual": label_arr - oof_preds,
        "in_graph": in_graph_mask,
    })
    pred_df.write_csv(OUT_PRED)
    print(f"wrote {OUT_PRED.relative_to(ROOT)}")

    # Markdown report
    lines = ["# Phase 2 Training Report — Originality head with stratified CV", ""]
    lines.append(f"Encoder: `encoder_base.pt` (frozen, 32-dim embeddings on the augmented 98-node graph).")
    lines.append(f"Loss: KL(softmax || y_norm) + {LAMBDA_MSE} · MSE(raw, y_scaled).")
    lines.append(f"Stratification: 5-fold by `in_graph` (41 True / 57 False).")
    lines.append("")
    lines.append("## Per-fold results")
    lines.append("")
    lines.append("| Fold | n_train | n_test | n_in | n_out | R² all | R² in | R² out | epochs |")
    lines.append("|------|---------|--------|------|-------|--------|-------|--------|--------|")
    for r in fold_results:
        lines.append(
            f"| {r['fold']} | {r['n_train']} | {r['n_test']} | {r['n_in_test']} | {r['n_out_test']} | "
            f"{r['r2_all']:+.3f} | {r['r2_in']:+.3f} | {r['r2_out']:+.3f} | {r['epochs_run']} |"
        )
    lines.append("")
    lines.append("## Aggregate (concatenated out-of-fold predictions)")
    lines.append("")
    lines.append("| Subset | n | R² |")
    lines.append("|--------|---|-----|")
    lines.append(f"| All | {int(valid.sum())} | {agg_r2_all:+.3f} |")
    lines.append(f"| In-graph (41 expected) | {int(in_full.sum())} | {agg_r2_in:+.3f} |")
    lines.append(f"| Out-of-graph (57 expected) | {int((~in_full).sum())} | {agg_r2_out:+.3f} |")
    lines.append("")
    lines.append("## Generalisation gap diagnostic")
    lines.append("")
    lines.append(f"`r2_in − r2_out = {gap:+.3f}`  →  **{gap_verdict}**")
    lines.append("")
    lines.append("| Gap | Verdict |")
    lines.append("|-----|---------|")
    lines.append("| < 0.05 | ✅ encoder generalises |")
    lines.append("| 0.05–0.15 | ⚠️ mild in-graph advantage |")
    lines.append("| > 0.15 | ❌ overfitting in-graph 41 |")
    lines.append("")
    OUT_REPORT.write_text("\n".join(lines))
    print(f"wrote {OUT_REPORT.relative_to(ROOT)}")

    # Curves plot — 5 subplots, one per fold
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, curve in enumerate(fold_curves):
        ax = axes[i]
        ax.plot(curve["train_loss"], label="train_loss", color="#444", lw=1)
        ax.plot(curve["test_r2_all"], label="r2_all", color="#1d9e75", lw=1.2)
        ax.plot(curve["test_r2_in"], label="r2_in", color="#7F77DD", lw=1.0, alpha=0.8)
        ax.plot(curve["test_r2_out"], label="r2_out", color="#D85A30", lw=1.0, alpha=0.8)
        ax.axhline(0, color="black", lw=0.4, alpha=0.5)
        ax.set_title(f"Fold {i + 1}")
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)
    # Last panel: aggregate bar chart
    ax = axes[5]
    ax.bar(["R² all", "R² in (41)", "R² out (57)"], [agg_r2_all, agg_r2_in, agg_r2_out],
           color=["#1d9e75", "#7F77DD", "#D85A30"])
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(f"Aggregate (gap={gap:+.3f})")
    ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Phase 2 — Originality head, stratified 5-fold CV", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT_CURVES, dpi=110)
    print(f"wrote {OUT_CURVES.relative_to(ROOT)}")

    OUT_LOG.write_text(json.dumps({
        "fold_results": fold_results,
        "aggregate": {"r2_all": agg_r2_all, "r2_in": agg_r2_in, "r2_out": agg_r2_out, "gap": gap},
        "config": {"epochs": EPOCHS, "patience": PATIENCE, "lr": LR, "weight_decay": WEIGHT_DECAY,
                   "lambda_mse": LAMBDA_MSE, "head_hidden": [HEAD_HIDDEN_1, HEAD_HIDDEN_2], "dropout": HEAD_DROPOUT,
                   "n_folds": N_FOLDS, "seed": SEED},
    }, indent=2))
    print(f"wrote {OUT_LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
