"""Phase 2 — production inference.

Re-trains the originality head on all 98 labels with the hparams that won
in train_originality.py CV (no holdout). Applies B1 (5-seed averaging) and
B2 (RidgeCV blend) — same as the CV pipeline — so production prediction
benefits from the same variance-reduction lifts. Produces:
  - originality_gnn.csv: per-repo predicted/actual/residual
  - submission.csv: 98 rows, parent="ethereum", weights summing to 1.0

The same loss is used as in train_originality.py: KL primary + MSE auxiliary.
A small inner validation slice is held out only for early stopping + α tuning.
"""

import re
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from train_encoder import EdgeAwareEncoder
from train_originality import (
    BLEND_ALPHAS,
    BLEND_MODE,
    LGBM_PARAMS,
    RIDGE_WEIGHT_LGBM,
    RIDGE_WEIGHT_NNLS,
    USE_FIXED_BLEND_ALPHA,
    USE_XGB,
    XGB_PARAMS,
    HEAD_DROPOUT,
    HEAD_HIDDEN_1,
    HEAD_HIDDEN_2,
    INNER_VAL_FRAC,
    LABEL_MAX,
    LABEL_MIN,
    LAMBDA_KL,
    LAMBDA_MSE,
    LR,
    OriginalityHead,
    PATIENCE,
    SEED,
    SEEDS_B1,
    WEIGHT_DECAY,
    EPOCHS,
    all_metrics,
    pairwise_accuracy,
    r2_score,
    tier_match_accuracy,
    within_tolerance_accuracy,
)

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "notebooks" / "phase2"
GRAPH = PHASE2 / "augmented_graph.pt"
ENCODER = PHASE2 / "encoder_base.pt"
ORIG_CSV = ROOT / "originality-predictions.csv"
OUT_PRED = PHASE2 / "originality_gnn.csv"
OUT_SUB = PHASE2 / "submission.csv"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(GRAPH, weights_only=False)
    repos: list[str] = data.repos
    repo_to_idx = {r: i for i, r in enumerate(repos)}
    in_graph_mask = data.in_graph.cpu().numpy().astype(bool)

    orig_df = pl.read_csv(ORIG_CSV).with_columns(
        pl.col("repo").map_elements(to_owner_repo, return_dtype=pl.Utf8)
    )
    label_arr = np.full(len(repos), np.nan, dtype=float)
    for r, o in zip(orig_df["repo"].to_list(), orig_df["originality"].to_list()):
        if r in repo_to_idx:
            label_arr[repo_to_idx[r]] = float(o)
    assert not np.isnan(label_arr).any(), "missing labels for some repos"

    # Frozen encoder
    encoder = EdgeAwareEncoder(in_ch=data.x.shape[1], hidden=64, out=32, layers=3, dropout=0.3).to(device)
    encoder.load_state_dict(torch.load(ENCODER, map_location=device))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    with torch.no_grad():
        embeddings = encoder(
            data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
        ).cpu().numpy()

    head_features = data.head_features.cpu().numpy()
    feat_dim = head_features.shape[1]

    # Inner stratified val split for early stopping (small fraction)
    rng = np.random.default_rng(SEED)
    strata = in_graph_mask.astype(int)
    val_size = max(int(len(repos) * INNER_VAL_FRAC), 8)
    val_pick = []
    for s in (0, 1):
        in_stratum = np.where(strata == s)[0]
        n_pick = max(int(round(val_size * len(in_stratum) / len(repos))), 1)
        val_pick.extend(rng.choice(in_stratum, size=min(n_pick, len(in_stratum)), replace=False).tolist())
    val_idx = np.array(sorted(val_pick))
    train_idx = np.array([i for i in range(len(repos)) if i not in set(val_idx.tolist())])
    print(f"final-fit split — train n={len(train_idx)}, inner val n={len(val_idx)} (early stop only)")

    emb_t = torch.tensor(embeddings, dtype=torch.float, device=device)
    hf_t = torch.tensor(head_features, dtype=torch.float, device=device)
    y_t = torch.tensor(label_arr, dtype=torch.float, device=device)

    def train_one_head(seed: int) -> np.ndarray:
        """Train a single head with the given seed; return raw output for all 98 nodes."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        head = OriginalityHead(
            embed_dim=embeddings.shape[1], feat_dim=feat_dim,
            hidden1=HEAD_HIDDEN_1, hidden2=HEAD_HIDDEN_2, dropout=HEAD_DROPOUT,
        ).to(device)
        opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-6)
        train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
        val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
        y_norm_train = y_t[train_t] / y_t[train_t].sum()
        y_scaled_train = (y_t[train_t] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)
        y_norm_val = y_t[val_t] / y_t[val_t].sum()
        y_scaled_val = (y_t[val_t] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)

        best_val = float("inf")
        best_state = None
        no_improve = 0
        for _epoch in range(1, EPOCHS + 1):
            head.train()
            opt.zero_grad()
            raw = head(emb_t[train_t], hf_t[train_t])
            w = F.softmax(raw, dim=0)
            L = LAMBDA_KL * F.kl_div(w.log().clamp(min=-15), y_norm_train, reduction="batchmean") + \
                LAMBDA_MSE * F.mse_loss(raw, y_scaled_train)
            L.backward()
            opt.step()
            head.eval()
            with torch.no_grad():
                raw_v = head(emb_t[val_t], hf_t[val_t])
                wv = F.softmax(raw_v, dim=0)
                val_loss = float(
                    (LAMBDA_KL * F.kl_div(wv.log().clamp(min=-15), y_norm_val, reduction="batchmean")
                     + LAMBDA_MSE * F.mse_loss(raw_v, y_scaled_val)).item()
                )
            sched.step(val_loss)
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= PATIENCE:
                break
        if best_state is not None:
            head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        head.eval()
        with torch.no_grad():
            raw_all = head(emb_t, hf_t).cpu().numpy()
        return raw_all

    # ── B1: train head with multiple seeds, calibrate each, average ──
    seed_preds = []
    for s in SEEDS_B1:
        raw_all = train_one_head(s)
        raw_train = raw_all[train_idx]
        y_train_real = label_arr[train_idx]
        var_t = float(np.var(raw_train))
        if var_t > 1e-9:
            cov_t = float(np.cov(raw_train, y_train_real, ddof=0)[0, 1])
            a = cov_t / var_t
            b = float(np.mean(y_train_real) - a * np.mean(raw_train))
        else:
            a, b = (LABEL_MAX - LABEL_MIN), LABEL_MIN
        seed_preds.append(np.clip(a * raw_all + b, LABEL_MIN, LABEL_MAX))
    gnn_pred = np.mean(np.stack(seed_preds, axis=0), axis=0)

    # ── B2: Ridge baseline + α-blend tuned on inner val ──
    ridge_alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    ridge = RidgeCV(alphas=ridge_alphas, cv=None)
    ridge.fit(head_features[train_idx], label_arr[train_idx])
    ridge_pred = np.clip(ridge.predict(head_features), LABEL_MIN, LABEL_MAX)

    # Tier 3a: tree-based ensemble (XGBoost or LightGBM)
    if BLEND_MODE == "ridge_lgbm":
        lgbm = LGBMRegressor(**LGBM_PARAMS)
        lgbm.fit(head_features[train_idx], label_arr[train_idx])
        lgbm_pred = np.clip(lgbm.predict(head_features), LABEL_MIN, LABEL_MAX)
        pred_originality = RIDGE_WEIGHT_LGBM * ridge_pred + (1 - RIDGE_WEIGHT_LGBM) * lgbm_pred
        print(f"B1: averaged {len(SEEDS_B1)} seeds | B2: Ridge L2 α={ridge.alpha_:g} | "
              f"blend: {RIDGE_WEIGHT_LGBM:.2f} Ridge + {1-RIDGE_WEIGHT_LGBM:.2f} LGBM")
    elif USE_XGB:
        xgb = XGBRegressor(**XGB_PARAMS)
        xgb.fit(head_features[train_idx], label_arr[train_idx])
        xgb_pred = np.clip(xgb.predict(head_features), LABEL_MIN, LABEL_MAX)
        if BLEND_MODE == "no_gnn":
            pred_originality = (ridge_pred + xgb_pred) / 2.0
            print(f"B1: averaged {len(SEEDS_B1)} seeds | B2: Ridge L2 α={ridge.alpha_:g} | "
                  f"blend: Ridge+XGB / 2 (no GNN)")
        elif BLEND_MODE == "no_gnn_nnls":
            pred_originality = RIDGE_WEIGHT_NNLS * ridge_pred + (1 - RIDGE_WEIGHT_NNLS) * xgb_pred
            print(f"B1: averaged {len(SEEDS_B1)} seeds | B2: Ridge L2 α={ridge.alpha_:g} | "
                  f"blend: {RIDGE_WEIGHT_NNLS:.2f} Ridge + {1-RIDGE_WEIGHT_NNLS:.2f} XGB (NNLS-optimal)")
        else:
            pred_originality = (gnn_pred + ridge_pred + xgb_pred) / 3.0
            print(f"B1: averaged {len(SEEDS_B1)} seeds | B2: Ridge L2 α={ridge.alpha_:g} | "
                  f"3a: XGBoost — equal 1/3 blend (GNN+Ridge+XGB)")
    else:
        if USE_FIXED_BLEND_ALPHA is not None:
            best_alpha = float(USE_FIXED_BLEND_ALPHA)
            alpha_msg = f"fixed α*={best_alpha:.2f}"
        else:
            y_val_real = label_arr[val_idx]
            best_alpha, best_alpha_r2 = 0.5, -float("inf")
            for alpha in BLEND_ALPHAS:
                blend_val = alpha * ridge_pred[val_idx] + (1 - alpha) * gnn_pred[val_idx]
                r2_v = r2_score(blend_val, y_val_real)
                if r2_v > best_alpha_r2:
                    best_alpha_r2, best_alpha = r2_v, alpha
            alpha_msg = f"inner-val tuned α*={best_alpha:.2f} (val R²={best_alpha_r2:+.3f})"
        pred_originality = best_alpha * ridge_pred + (1 - best_alpha) * gnn_pred
        print(f"B1: averaged {len(SEEDS_B1)} seeds | B2: Ridge L2 α={ridge.alpha_:g}, {alpha_msg}")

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

    # submission.csv: softmax over the calibrated predictions (in [0.22, 0.80])
    # with a temperature so weights don't all flatten. Higher T → flatter; T=1
    # is fine since predicted range is already ~0.5 wide.
    softmax_input = pred_originality / 0.1   # T=0.1 sharpens; tuned for spread
    weights = np.exp(softmax_input - softmax_input.max())
    weights = weights / weights.sum()
    weights = weights / weights.sum()  # explicit float-drift guard
    assert abs(weights.sum() - 1.0) < 1e-6, f"weights sum {weights.sum()} != 1"
    sub_df = pl.DataFrame({
        "repo": [f"https://github.com/{r}" for r in repos],
        "parent": ["ethereum"] * len(repos),
        "weight": weights,
    }).sort("weight", descending=True)
    sub_df.write_csv(OUT_SUB)
    print(f"wrote {OUT_SUB.relative_to(ROOT)}  (sum={weights.sum():.10f}, max={weights.max():.5f}, min={weights.min():.5f})")


if __name__ == "__main__":
    main()
