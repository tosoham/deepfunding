"""Phase 2.6 final — production inference.

Re-fits the Ridge + LightGBM blend on all 98 originality labels (no holdout)
with the hparams that won in train_originality.py CV. Produces:
  - originality_gnn.csv: per-repo predicted/actual/residual table
  - submission.csv:      98 rows, parent="ethereum", weights summing to 1.0

Same blend as the CV pipeline (0.50 Ridge + 0.50 LightGBM) so the production
prediction inherits the same lifts (B1+B2 ensemble + tuned LGBM).
"""

import re
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.linear_model import RidgeCV
from lightgbm import LGBMRegressor

from train_originality import (
    LABEL_MAX,
    LABEL_MIN,
    LGBM_PARAMS,
    RIDGE_ALPHAS,
    RIDGE_WEIGHT,
    SEED,
    all_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "notebooks" / "phase2"
GRAPH = PHASE2 / "augmented_graph.pt"
ORIG_CSV = ROOT / "originality-predictions.csv"
OUT_PRED = PHASE2 / "originality_gnn.csv"
OUT_SUB = PHASE2 / "submission.csv"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
SOFTMAX_TEMPERATURE = 0.1   # T → 0 sharpens differences; 1.0 nearly-uniform.


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    data = torch.load(GRAPH, weights_only=False)
    repos: list[str] = data.repos
    repo_to_idx = {r: i for i, r in enumerate(repos)}
    head_features = data.head_features.cpu().numpy()
    in_graph_mask = data.in_graph.cpu().numpy().astype(bool)

    orig_df = pl.read_csv(ORIG_CSV).with_columns(
        pl.col("repo").map_elements(to_owner_repo, return_dtype=pl.Utf8)
    )
    label_arr = np.full(len(repos), np.nan, dtype=float)
    for r, o in zip(orig_df["repo"].to_list(), orig_df["originality"].to_list()):
        if r in repo_to_idx:
            label_arr[repo_to_idx[r]] = float(o)
    assert not np.isnan(label_arr).any(), "missing labels for some repos"

    # No holdout — fit both base models on all 98 labels.
    ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=None)
    ridge.fit(head_features, label_arr)
    ridge_pred = np.clip(ridge.predict(head_features), LABEL_MIN, LABEL_MAX)

    lgbm = LGBMRegressor(**LGBM_PARAMS)
    lgbm.fit(head_features, label_arr)
    lgbm_pred = np.clip(lgbm.predict(head_features), LABEL_MIN, LABEL_MAX)

    pred_originality = RIDGE_WEIGHT * ridge_pred + (1 - RIDGE_WEIGHT) * lgbm_pred
    print(f"production fit | Ridge L2 α={ridge.alpha_:g} | "
          f"blend: {RIDGE_WEIGHT:.2f} Ridge + {1 - RIDGE_WEIGHT:.2f} LGBM")

    # Per-repo predictions table (vs real, residuals)
    pred_df = pl.DataFrame({
        "repo": repos,
        "originality_real": label_arr,
        "originality_predicted": pred_originality,
        "residual": label_arr - pred_originality,
        "in_graph": in_graph_mask,
    }).sort("originality_predicted", descending=True)
    pred_df.write_csv(OUT_PRED)

    mae = float(np.mean(np.abs(label_arr - pred_originality)))
    rmse = float(np.sqrt(np.mean((label_arr - pred_originality) ** 2)))
    in_pred_metrics = all_metrics(pred_originality, label_arr)
    print(f"wrote {OUT_PRED.relative_to(ROOT)}")
    print(f"  in-sample MAE={mae:.4f}, RMSE={rmse:.4f}")
    print(f"  in-sample R²={in_pred_metrics['r2']:+.3f}, pairwise={in_pred_metrics['pairwise_acc']:.3f}, "
          f"within±0.10={in_pred_metrics['within_tol_acc']:.3f}, tier={in_pred_metrics['tier_acc']:.3f}")
    print(f"  prediction range: [{pred_originality.min():.3f}, {pred_originality.max():.3f}], "
          f"spread={pred_originality.max() - pred_originality.min():.3f}")

    # submission.csv: temperature-softmax over the calibrated [0.22, 0.80] preds,
    # then re-normalise to guard against float drift.
    softmax_input = pred_originality / SOFTMAX_TEMPERATURE
    weights = np.exp(softmax_input - softmax_input.max())
    weights = weights / weights.sum()
    weights = weights / weights.sum()
    assert abs(weights.sum() - 1.0) < 1e-6, f"weights sum {weights.sum()} != 1"
    sub_df = pl.DataFrame({
        "repo": [f"https://github.com/{r}" for r in repos],
        "parent": ["ethereum"] * len(repos),
        "weight": weights,
    }).sort("weight", descending=True)
    sub_df.write_csv(OUT_SUB)
    print(f"wrote {OUT_SUB.relative_to(ROOT)}  (sum={weights.sum():.10f}, "
          f"max={weights.max():.5f}, min={weights.min():.5f})")


if __name__ == "__main__":
    main()
