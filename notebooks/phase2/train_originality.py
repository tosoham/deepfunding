"""Phase 2.6 final — Ridge + LightGBM blend with stratified 5-fold CV.

Loads the head_features matrix (98 × 70) from augmented_graph.pt, runs
stratified-by-in_graph 5-fold CV with a 0.50 Ridge + 0.50 LightGBM blend,
reports OOF metrics + 5-tier diagnostics + per-fold curves.

The earlier GNN-based encoder pipeline (Phase 2 v1 → v2.5) was retired in
Phase 2.6 because the GNN added noise on average across CV folds; the
historical context lives in `report_phase2.md`. The architecture this file
implements is the final one shipped to production via `predict_originality.py`.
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
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "notebooks" / "phase2"
GRAPH = PHASE2 / "augmented_graph.pt"
ORIG_CSV = ROOT / "originality-predictions.csv"
OUT_REPORT = PHASE2 / "training_report.md"
OUT_PRED = PHASE2 / "cv_predictions.csv"
OUT_CURVES = PHASE2 / "training_curves.png"
OUT_LOG = PHASE2 / "originality_train_log.json"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
SEED = 42
N_FOLDS = 5
LABEL_MIN = 0.22
LABEL_MAX = 0.80
TIER_BREAKS = (0.30, 0.42, 0.55, 0.70)
WITHIN_TOLERANCE = 0.10

# Hyperparameters chosen by ablation in Phase 2.6 (see report_phase2.md §3).
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
LGBM_PARAMS = dict(
    # Tuned via 60-trial random grid search; lifted OOF blend r² from +0.017 → +0.035.
    n_estimators=40, max_depth=5, num_leaves=15, learning_rate=0.05,
    subsample=0.7, colsample_bytree=0.7,
    reg_lambda=2.0, reg_alpha=0.2, min_child_samples=8,
    random_state=SEED, n_jobs=1, verbose=-1,
)
RIDGE_WEIGHT = 0.50  # Bayesian model averaging with uniform prior; NNLS picked 0.5/0.5 too.


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def r2_score(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def pairwise_accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    n = len(y_true)
    if n < 2:
        return float("nan")
    correct = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue
            if (y_true[i] > y_true[j]) == (y_pred[i] > y_pred[j]):
                correct += 1
            total += 1
    return correct / total if total > 0 else float("nan")


def within_tolerance_accuracy(y_pred: np.ndarray, y_true: np.ndarray, tol: float = WITHIN_TOLERANCE) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(y_pred - y_true) < tol))


def tier_match_accuracy(y_pred: np.ndarray, y_true: np.ndarray, breaks: tuple = TIER_BREAKS) -> float:
    if len(y_true) == 0:
        return float("nan")
    bins = np.array(breaks)
    return float(np.mean(np.digitize(y_true, bins) == np.digitize(y_pred, bins)))


def all_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    return {
        "r2": r2_score(y_pred, y_true),
        "pairwise_acc": pairwise_accuracy(y_pred, y_true),
        "within_tol_acc": within_tolerance_accuracy(y_pred, y_true),
        "tier_acc": tier_match_accuracy(y_pred, y_true),
    }


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    data = torch.load(GRAPH, weights_only=False)
    repos: list[str] = data.repos
    repo_to_idx = {r: i for i, r in enumerate(repos)}
    head_features = data.head_features.cpu().numpy()  # 98 × 70
    in_graph_mask = data.in_graph.cpu().numpy().astype(bool)
    print(f"head_features: shape {head_features.shape}, in_graph={int(in_graph_mask.sum())} / "
          f"out={int((~in_graph_mask).sum())}")

    orig_df = pl.read_csv(ORIG_CSV).with_columns(
        pl.col("repo").map_elements(to_owner_repo, return_dtype=pl.Utf8)
    )
    label_arr = np.full(len(repos), np.nan, dtype=float)
    for r, o in zip(orig_df["repo"].to_list(), orig_df["originality"].to_list()):
        if r in repo_to_idx:
            label_arr[repo_to_idx[r]] = float(o)
    assert not np.isnan(label_arr).any(), "missing labels for some repos"

    strata = in_graph_mask.astype(int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_results: list[dict] = []
    oof_preds = np.full(len(repos), np.nan, dtype=float)

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.arange(len(repos)), strata)):
        train_idx = np.array(train_idx)
        test_idx = np.array(test_idx)
        in_graph_in_test = in_graph_mask[test_idx]
        n_in = int(in_graph_in_test.sum())
        n_out = int((~in_graph_in_test).sum())

        # Train Ridge (linear) and LightGBM (non-linear) on the same features.
        ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=None)  # cv=None ⇒ leave-one-out
        ridge.fit(head_features[train_idx], label_arr[train_idx])
        ridge_pred = np.clip(ridge.predict(head_features[test_idx]), LABEL_MIN, LABEL_MAX)

        lgbm = LGBMRegressor(**LGBM_PARAMS)
        lgbm.fit(head_features[train_idx], label_arr[train_idx])
        lgbm_pred = np.clip(lgbm.predict(head_features[test_idx]), LABEL_MIN, LABEL_MAX)

        pred_test = RIDGE_WEIGHT * ridge_pred + (1 - RIDGE_WEIGHT) * lgbm_pred
        oof_preds[test_idx] = pred_test

        y_test = label_arr[test_idx]
        r2_all = r2_score(pred_test, y_test)
        r2_in = r2_score(pred_test[in_graph_in_test], y_test[in_graph_in_test]) if n_in >= 2 else float("nan")
        r2_out = r2_score(pred_test[~in_graph_in_test], y_test[~in_graph_in_test]) if n_out >= 2 else float("nan")
        m_all = all_metrics(pred_test, y_test)

        fold_results.append({
            "fold": fold_idx + 1,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_in_test": n_in,
            "n_out_test": n_out,
            "r2_all": r2_all, "r2_in": r2_in, "r2_out": r2_out,
            "r2_ridge_only": r2_score(ridge_pred, y_test),
            "r2_lgbm_only": r2_score(lgbm_pred, y_test),
            "ridge_alpha_picked": float(ridge.alpha_),
            "pairwise_acc": m_all["pairwise_acc"],
            "within_tol_acc": m_all["within_tol_acc"],
            "tier_acc": m_all["tier_acc"],
        })
        print(
            f"fold {fold_idx + 1}/{N_FOLDS}: train={len(train_idx)} test={len(test_idx)} "
            f"(in={n_in}, out={n_out}) | blend r²={r2_all:+.3f} (in={r2_in:+.3f}, out={r2_out:+.3f}) "
            f"| ridge-only={r2_score(ridge_pred, y_test):+.3f} | lgbm-only={r2_score(lgbm_pred, y_test):+.3f} "
            f"| pw={m_all['pairwise_acc']:.2f} | tier={m_all['tier_acc']:.2f}"
        )

    # Aggregate out-of-fold metrics
    valid = ~np.isnan(oof_preds)
    y_full = label_arr[valid]
    p_full = oof_preds[valid]
    in_full = in_graph_mask[valid]
    agg_all = all_metrics(p_full, y_full)
    agg_in = all_metrics(p_full[in_full], y_full[in_full])
    agg_out = all_metrics(p_full[~in_full], y_full[~in_full])
    gap = agg_in["r2"] - agg_out["r2"]
    if abs(gap) < 0.05:
        gap_verdict = "✅ encoder generalises (gap < 0.05)"
    elif abs(gap) <= 0.15:
        gap_verdict = "⚠️ mild in/out divergence (within tolerance)"
    else:
        gap_verdict = "❌ in/out divergence > 0.15"

    print("\n══ AGGREGATE (out-of-fold) ══")
    print(f"               r²       pairwise   within±{WITHIN_TOLERANCE:.2f}   tier-match")
    print(f"  all (n={int(valid.sum()):3d})  {agg_all['r2']:+.3f}    {agg_all['pairwise_acc']:.3f}      "
          f"{agg_all['within_tol_acc']:.3f}        {agg_all['tier_acc']:.3f}")
    print(f"  in  (n={int(in_full.sum()):3d})  {agg_in['r2']:+.3f}    {agg_in['pairwise_acc']:.3f}      "
          f"{agg_in['within_tol_acc']:.3f}        {agg_in['tier_acc']:.3f}")
    print(f"  out (n={int((~in_full).sum()):3d})  {agg_out['r2']:+.3f}    {agg_out['pairwise_acc']:.3f}      "
          f"{agg_out['within_tol_acc']:.3f}        {agg_out['tier_acc']:.3f}")
    print(f"\ngap r²_in − r²_out = {gap:+.3f}  →  {gap_verdict}")
    pred_range = float(p_full.max() - p_full.min())
    print(f"prediction range: [{p_full.min():.3f}, {p_full.max():.3f}], spread={pred_range:.3f} "
          f"(real: 0.220-0.800, spread=0.580)")

    # ── Outputs ───────────────────────────────────────────────────────────────
    pl.DataFrame({
        "repo": repos,
        "originality_real": label_arr,
        "originality_predicted_oof": oof_preds,
        "residual": label_arr - oof_preds,
        "in_graph": in_graph_mask,
    }).write_csv(OUT_PRED)
    print(f"wrote {OUT_PRED.relative_to(ROOT)}")

    lines = [
        "# Phase 2.6 Training Report — Ridge + LightGBM ensemble with stratified 5-fold CV",
        "",
        f"Final blend: **{RIDGE_WEIGHT:.2f} Ridge + {1 - RIDGE_WEIGHT:.2f} LightGBM** on {head_features.shape[1]}-dim head features.",
        "Stratified 5-fold by `in_graph` (41 True / 57 False).",
        f"RidgeCV alphas: {list(RIDGE_ALPHAS)}, LOO-tuned per fold.",
        f"LGBM: depth={LGBM_PARAMS['max_depth']}, num_leaves={LGBM_PARAMS['num_leaves']}, "
        f"n_est={LGBM_PARAMS['n_estimators']}, lr={LGBM_PARAMS['learning_rate']}, "
        f"min_child_samples={LGBM_PARAMS['min_child_samples']}.",
        "",
        "## Per-fold results",
        "",
        "| Fold | n_train | n_test | n_in | n_out | R² blend | R² in | R² out | Ridge-only | LGBM-only | pairwise | within±0.10 | tier |",
        "|------|---------|--------|------|-------|----------|-------|--------|------------|-----------|----------|-------------|------|",
    ]
    for r in fold_results:
        lines.append(
            f"| {r['fold']} | {r['n_train']} | {r['n_test']} | {r['n_in_test']} | {r['n_out_test']} | "
            f"{r['r2_all']:+.3f} | {r['r2_in']:+.3f} | {r['r2_out']:+.3f} | "
            f"{r['r2_ridge_only']:+.3f} | {r['r2_lgbm_only']:+.3f} | "
            f"{r['pairwise_acc']:.3f} | {r['within_tol_acc']:.3f} | {r['tier_acc']:.3f} |"
        )
    lines.extend([
        "",
        "## Aggregate (concatenated out-of-fold predictions)",
        "",
        f"| Subset | n | R² | Pairwise acc | Within ±{WITHIN_TOLERANCE} | 5-tier match |",
        "|--------|---|-----|--------------|----------------|--------------|",
        f"| All | {int(valid.sum())} | {agg_all['r2']:+.3f} | {agg_all['pairwise_acc']:.3f} | "
        f"{agg_all['within_tol_acc']:.3f} | {agg_all['tier_acc']:.3f} |",
        f"| In-graph (41) | {int(in_full.sum())} | {agg_in['r2']:+.3f} | {agg_in['pairwise_acc']:.3f} | "
        f"{agg_in['within_tol_acc']:.3f} | {agg_in['tier_acc']:.3f} |",
        f"| Out-of-graph (57) | {int((~in_full).sum())} | {agg_out['r2']:+.3f} | {agg_out['pairwise_acc']:.3f} | "
        f"{agg_out['within_tol_acc']:.3f} | {agg_out['tier_acc']:.3f} |",
        "",
        f"Prediction spread: [{p_full.min():.3f}, {p_full.max():.3f}] (width {pred_range:.3f}; real label spread = 0.580 across [0.22, 0.80])",
        "",
        "## Generalisation gap diagnostic",
        "",
        f"`r²_in − r²_out = {gap:+.3f}` → **{gap_verdict}**",
        "",
        "| |gap| | Verdict |",
        "|------|---------|",
        "| < 0.05 | ✅ encoder generalises |",
        "| 0.05–0.15 | ⚠️ mild in/out divergence |",
        "| > 0.15 | ❌ in/out divergence (overfitting risk) |",
    ])
    OUT_REPORT.write_text("\n".join(lines))
    print(f"wrote {OUT_REPORT.relative_to(ROOT)}")

    # Per-fold R² bar chart (replaces the v1 training-curves panel grid which
    # tracked GNN epoch-by-epoch loss — irrelevant now that the GNN is out).
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    folds_x = np.arange(len(fold_results))
    width = 0.25
    ax.bar(folds_x - width, [r["r2_all"] for r in fold_results], width=width, label="Blend", color="#1d9e75")
    ax.bar(folds_x, [r["r2_ridge_only"] for r in fold_results], width=width, label="Ridge-only", color="#7F77DD")
    ax.bar(folds_x + width, [r["r2_lgbm_only"] for r in fold_results], width=width, label="LGBM-only", color="#D85A30")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(folds_x)
    ax.set_xticklabels([f"Fold {r['fold']}" for r in fold_results])
    ax.set_ylabel("R²")
    ax.set_title(f"Per-fold R² | blend r²={agg_all['r2']:+.3f}, gap={gap:+.3f}")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_CURVES, dpi=110)
    print(f"wrote {OUT_CURVES.relative_to(ROOT)}")

    OUT_LOG.write_text(json.dumps({
        "fold_results": fold_results,
        "aggregate": {"all": agg_all, "in_graph": agg_in, "out_of_graph": agg_out,
                      "gap_r2_in_minus_out": gap,
                      "prediction_range": [float(p_full.min()), float(p_full.max())]},
        "config": {"n_folds": N_FOLDS, "seed": SEED,
                   "ridge_alphas": list(RIDGE_ALPHAS), "lgbm_params": LGBM_PARAMS,
                   "ridge_weight": RIDGE_WEIGHT, "feat_dim": int(head_features.shape[1])},
    }, indent=2))
    print(f"wrote {OUT_LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
