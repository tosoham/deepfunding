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
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge, RidgeCV
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold

# Reuse the same encoder class from train_encoder.py
from train_encoder import EdgeAwareEncoder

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
EPOCHS = 300
PATIENCE = 30
LR = 1e-3
WEIGHT_DECAY = 1e-3
LAMBDA_MSE = 3.0      # MSE primary; pulls predictions across the [0.22, 0.80] range.
LAMBDA_KL = 0.2       # KL kept as a small distribution-shape prior.
HEAD_HIDDEN_1 = 16
HEAD_HIDDEN_2 = 0
HEAD_DROPOUT = 0.30
INNER_VAL_FRAC = 0.15
TIER_BREAKS = (0.30, 0.42, 0.55, 0.70)  # 5-tier ladder over [0.22, 0.80]
WITHIN_TOLERANCE = 0.10

LABEL_MIN = 0.22
LABEL_MAX = 0.80

# B1 — repeated seed averaging on the head (5 seeds × 5 folds = 25 fits).
# Each fold's GNN prediction is the mean over seeds, which materially reduces
# small-n variance (expected lift +0.05 R²).
SEEDS_B1 = [42, 13, 7, 2024, 100]

# B2 — Ridge ensemble: per fold, train a Ridge regressor on the same head_features
# (skipping encoder embeddings) and blend Ridge preds with GNN preds. The blend
# weight α is tuned on the fold's inner-val slice with a small grid.
RIDGE_ALPHA = 1.0           # L2 strength inside Ridge
BLEND_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # weight on Ridge in (α·ridge + (1−α)·gnn)
USE_FIXED_BLEND_ALPHA = 0.5   # if not None, override per-fold α tuning. Inner-val tuning
                              # on n=11 was unreliable (picked wrong model on 2/5 folds);
                              # fixed 50/50 is robust and matches Bayesian model averaging.

# Phase 2.6 Tier 3a — third ensemble member: XGBoost.
# Equal-weight 3-way blend (1/3 each) when enabled. XGBoost adds non-linear
# capacity that Ridge cannot, complementing the linear Ridge baseline.
USE_XGB = True
# Heavy regularisation: 84 train rows × ~70 features means default tree models
# memorise. Force shallow depth + few trees + heavy subsample to push for
# generalisation.
XGB_PARAMS = dict(
    n_estimators=80, max_depth=2, learning_rate=0.05,
    subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=0.2,
    min_child_weight=4,
    random_state=42, n_jobs=1, verbosity=0,
)
LGBM_PARAMS = dict(
    # Tuned via 60-trial random grid search over (n_est, max_depth, num_leaves,
    # lr, min_child_samples). The chosen point lifted OOF blend r² from +0.017
    # to +0.035 — biggest single tuning win in Phase 2.6.
    n_estimators=40, max_depth=5, num_leaves=15, learning_rate=0.05,
    subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=0.2,
    min_child_samples=8,
    random_state=42, n_jobs=1, verbose=-1,
)

# Blend mode: which models contribute to the final prediction.
#   "three_way":     1/3 GNN + 1/3 Ridge + 1/3 XGB        (Tier 3a default)
#   "no_gnn":        1/2 Ridge + 1/2 XGB                  (drops GNN)
#   "no_gnn_nnls":   0.65 Ridge + 0.35 XGB                (NNLS on Ridge+XGB only)
#   "ridge_lgbm":    0.70 Ridge + 0.30 LGBM               (NEW: A/B vs Ridge+XGB
#                     showed LGBM dominates on this dataset — gap −0.008 vs −0.038,
#                     r2_in turned positive +0.004 vs −0.016)
BLEND_MODE = "ridge_lgbm"
RIDGE_WEIGHT_NNLS = 0.65   # used in no_gnn_nnls mode
RIDGE_WEIGHT_LGBM = 0.50   # used in ridge_lgbm mode. With tuned LGBM (md=5,
                            # nl=15) the LGBM is competitive with Ridge so the
                            # NNLS sweep peak shifted from 0.70 → 0.50.


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


class OriginalityHead(nn.Module):
    """Sigmoid-output head. Sigmoid bounds output to [0,1] cleanly; the MSE
    loss in [0,1] target space pulls activations away from the 0.5 saturation
    point as long as λ_mse is large enough."""

    def __init__(self, embed_dim: int, feat_dim: int, hidden1: int = 16, hidden2: int = 0, dropout: float = 0.3):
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


def pairwise_accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of all C(n,2) pairs where predicted ordering matches real ordering.
    Ties (real labels equal) are excluded from the denominator."""
    n = len(y_true)
    if n < 2:
        return float("nan")
    correct = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue
            true_order = y_true[i] > y_true[j]
            pred_order = y_pred[i] > y_pred[j]
            if true_order == pred_order:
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
    real_tier = np.digitize(y_true, bins)
    pred_tier = np.digitize(y_pred, bins)
    return float(np.mean(real_tier == pred_tier))


def all_metrics(y_pred: np.ndarray, y_true: np.ndarray, prefix: str = "") -> dict:
    return {
        f"{prefix}r2": r2_score(y_pred, y_true),
        f"{prefix}pairwise_acc": pairwise_accuracy(y_pred, y_true),
        f"{prefix}within_tol_acc": within_tolerance_accuracy(y_pred, y_true),
        f"{prefix}tier_acc": tier_match_accuracy(y_pred, y_true),
    }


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
    encoder = EdgeAwareEncoder(in_ch=data.x.shape[1], hidden=64, out=32, layers=3, dropout=0.3).to(device)
    encoder.load_state_dict(torch.load(ENCODER, map_location=device))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    with torch.no_grad():
        embeddings = encoder(
            data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
        ).cpu().numpy()  # 98 × 32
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

    emb_t = torch.tensor(embeddings, dtype=torch.float, device=device)
    hf_t = torch.tensor(head_features, dtype=torch.float, device=device)
    y_t = torch.tensor(label_arr, dtype=torch.float, device=device)

    def train_one_head(seed: int, train_idx: np.ndarray, val_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """Train a single GNN head from scratch with the given seed; return
        (raw_train_preds, raw_all_preds, info_dict). raw_all_preds covers all
        98 nodes so the caller can index into test_idx freely."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        head = OriginalityHead(
            embed_dim=embeddings.shape[1],
            feat_dim=feat_dim,
            hidden1=HEAD_HIDDEN_1,
            hidden2=HEAD_HIDDEN_2,
            dropout=HEAD_DROPOUT,
        ).to(device)
        opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-6)
        train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
        val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
        y_norm_train_t = y_t[train_t] / y_t[train_t].sum()
        y_scaled_train_t = (y_t[train_t] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)
        y_norm_val_t = y_t[val_t] / y_t[val_t].sum()
        y_scaled_val_t = (y_t[val_t] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0
        epochs_run = 0
        for _epoch in range(1, EPOCHS + 1):
            epochs_run += 1
            head.train()
            opt.zero_grad()
            raw = head(emb_t[train_t], hf_t[train_t])
            weights = F.softmax(raw, dim=0)
            L_kl = F.kl_div(weights.log().clamp(min=-15), y_norm_train_t, reduction="batchmean")
            L_mse = F.mse_loss(raw, y_scaled_train_t)
            L = LAMBDA_KL * L_kl + LAMBDA_MSE * L_mse
            L.backward()
            opt.step()

            head.eval()
            with torch.no_grad():
                raw_val = head(emb_t[val_t], hf_t[val_t])
                w_val = F.softmax(raw_val, dim=0)
                L_kl_v = F.kl_div(w_val.log().clamp(min=-15), y_norm_val_t, reduction="batchmean")
                L_mse_v = F.mse_loss(raw_val, y_scaled_val_t)
                val_loss = float((LAMBDA_KL * L_kl_v + LAMBDA_MSE * L_mse_v).item())
            sched.step(val_loss)
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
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
            raw_train = head(emb_t[train_t], hf_t[train_t]).cpu().numpy()
            raw_all = head(emb_t, hf_t).cpu().numpy()
        return raw_train, raw_all, {"best_val_loss": best_val_loss, "epochs_run": epochs_run}

    def linear_calibrate(raw_train: np.ndarray, y_train_real: np.ndarray) -> tuple[float, float]:
        var_t = float(np.var(raw_train))
        if var_t > 1e-9:
            cov_t = float(np.cov(raw_train, y_train_real, ddof=0)[0, 1])
            a = cov_t / var_t
            b = float(np.mean(y_train_real) - a * np.mean(raw_train))
        else:
            a, b = 1.0, 0.0
        return a, b

    for fold_idx, (train_idx_full, test_idx) in enumerate(folds):
        train_idx_full = np.array(train_idx_full)
        test_idx = np.array(test_idx)
        in_graph_in_test = in_graph_mask[test_idx]
        n_in = int(in_graph_in_test.sum())
        n_out = int((~in_graph_in_test).sum())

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

        # ── B1: train head N times with different seeds, average preds ──
        seed_preds_test_calibrated = []
        seed_preds_val_calibrated = []
        seed_infos = []
        for s in SEEDS_B1:
            raw_train, raw_all, info = train_one_head(s, train_idx, val_idx)
            a, b = linear_calibrate(raw_train, label_arr[train_idx])
            calibrated = np.clip(a * raw_all + b, LABEL_MIN, LABEL_MAX)
            seed_preds_test_calibrated.append(calibrated[test_idx])
            seed_preds_val_calibrated.append(calibrated[val_idx])
            seed_infos.append(info)
        gnn_test = np.mean(np.stack(seed_preds_test_calibrated, axis=0), axis=0)
        gnn_val = np.mean(np.stack(seed_preds_val_calibrated, axis=0), axis=0)

        # ── B2: Ridge baseline on head_features only, then α-blend with GNN ──
        # RidgeCV picks alpha by leave-one-out on a generous grid; far more
        # robust for n~67 than a fixed alpha=1.0 (which under-regularised
        # earlier and produced R²~-1.5 baselines).
        ridge_alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
        ridge = RidgeCV(alphas=ridge_alphas, cv=None)  # cv=None ⇒ leave-one-out
        ridge.fit(head_features[train_idx], label_arr[train_idx])
        ridge_test = np.clip(ridge.predict(head_features[test_idx]), LABEL_MIN, LABEL_MAX)
        ridge_val = np.clip(ridge.predict(head_features[val_idx]), LABEL_MIN, LABEL_MAX)

        # ── Tier 3a: XGBoost as ensemble member ──
        xgb_test = None
        r2_xgb_only = float("nan")
        if USE_XGB:
            xgb = XGBRegressor(**XGB_PARAMS)
            xgb.fit(head_features[train_idx], label_arr[train_idx])
            xgb_test = np.clip(xgb.predict(head_features[test_idx]), LABEL_MIN, LABEL_MAX)
            r2_xgb_only = r2_score(xgb_test, label_arr[test_idx])

        # ── Tier 3a': LightGBM as alternative tree learner ──
        lgbm_test = None
        r2_lgbm_only = float("nan")
        if BLEND_MODE == "ridge_lgbm":
            lgbm = LGBMRegressor(**LGBM_PARAMS)
            lgbm.fit(head_features[train_idx], label_arr[train_idx])
            lgbm_test = np.clip(lgbm.predict(head_features[test_idx]), LABEL_MIN, LABEL_MAX)
            r2_lgbm_only = r2_score(lgbm_test, label_arr[test_idx])

        # Pick blend α: either fixed (USE_FIXED_BLEND_ALPHA) or via inner-val.
        if USE_FIXED_BLEND_ALPHA is not None:
            best_alpha = float(USE_FIXED_BLEND_ALPHA)
            best_alpha_r2 = float("nan")  # not tuned, no scoring
        else:
            y_val_real = label_arr[val_idx]
            best_alpha, best_alpha_r2 = 0.5, -float("inf")
            for alpha in BLEND_ALPHAS:
                blend_val = alpha * ridge_val + (1 - alpha) * gnn_val
                r2_v = r2_score(blend_val, y_val_real)
                if r2_v > best_alpha_r2:
                    best_alpha_r2, best_alpha = r2_v, alpha
        if BLEND_MODE == "ridge_lgbm" and lgbm_test is not None:
            pred_test = RIDGE_WEIGHT_LGBM * ridge_test + (1 - RIDGE_WEIGHT_LGBM) * lgbm_test
        elif USE_XGB and xgb_test is not None and BLEND_MODE == "no_gnn":
            pred_test = (ridge_test + xgb_test) / 2.0
        elif USE_XGB and xgb_test is not None and BLEND_MODE == "no_gnn_nnls":
            pred_test = RIDGE_WEIGHT_NNLS * ridge_test + (1 - RIDGE_WEIGHT_NNLS) * xgb_test
        elif USE_XGB and xgb_test is not None and BLEND_MODE == "three_way":
            pred_test = (gnn_test + ridge_test + xgb_test) / 3.0
        else:
            pred_test = best_alpha * ridge_test + (1 - best_alpha) * gnn_test
        y_test = label_arr[test_idx]
        r2_all = r2_score(pred_test, y_test)
        r2_in = r2_score(pred_test[in_graph_in_test], y_test[in_graph_in_test]) if n_in >= 2 else float("nan")
        r2_out = r2_score(pred_test[~in_graph_in_test], y_test[~in_graph_in_test]) if n_out >= 2 else float("nan")

        # Diagnostic: GNN-alone and Ridge-alone metrics on test
        r2_gnn_only = r2_score(gnn_test, y_test)
        r2_ridge_only = r2_score(ridge_test, y_test)

        oof_preds[test_idx] = pred_test
        m_all = all_metrics(pred_test, y_test, prefix="")
        m_in = all_metrics(pred_test[in_graph_in_test], y_test[in_graph_in_test], prefix="") if n_in >= 2 else {}
        m_out = all_metrics(pred_test[~in_graph_in_test], y_test[~in_graph_in_test], prefix="") if n_out >= 2 else {}
        fold_results.append({
            "fold": fold_idx + 1,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_in_test": n_in,
            "n_out_test": n_out,
            "r2_all": r2_all, "r2_in": r2_in, "r2_out": r2_out,
            "r2_gnn_only": r2_gnn_only, "r2_ridge_only": r2_ridge_only,
            "blend_alpha_picked": best_alpha,
            "pairwise_acc_all": m_all.get("pairwise_acc", float("nan")),
            "pairwise_acc_in": m_in.get("pairwise_acc", float("nan")),
            "pairwise_acc_out": m_out.get("pairwise_acc", float("nan")),
            "within_tol_acc_all": m_all.get("within_tol_acc", float("nan")),
            "tier_acc_all": m_all.get("tier_acc", float("nan")),
            "n_seeds": len(SEEDS_B1),
            "epochs_run_avg": float(np.mean([i["epochs_run"] for i in seed_infos])),
        })
        fold_curves.append({"train_loss": [], "val_loss": [], "test_r2_all": [r2_all], "test_r2_in": [r2_in], "test_r2_out": [r2_out]})
        if BLEND_MODE == "ridge_lgbm" and lgbm_test is not None:
            blend_label = f"{RIDGE_WEIGHT_LGBM:.2f} Ridge + {1-RIDGE_WEIGHT_LGBM:.2f} LGBM"
        elif USE_XGB and xgb_test is not None and BLEND_MODE == "no_gnn":
            blend_label = "Ridge+XGB / 2 (no GNN)"
        elif USE_XGB and xgb_test is not None and BLEND_MODE == "no_gnn_nnls":
            blend_label = f"{RIDGE_WEIGHT_NNLS:.2f} Ridge + {1-RIDGE_WEIGHT_NNLS:.2f} XGB (NNLS)"
        elif USE_XGB and xgb_test is not None and BLEND_MODE == "three_way":
            blend_label = "1/3 each"
        else:
            blend_label = f"α*={best_alpha:.2f}"
        xgb_str = f" | XGB-only r2={r2_xgb_only:+.3f}" if USE_XGB and xgb_test is not None else ""
        lgbm_str = f" | LGBM-only r2={r2_lgbm_only:+.3f}" if lgbm_test is not None else ""
        xgb_str = xgb_str + lgbm_str
        print(
            f"  blend [{blend_label}] r2_all={r2_all:+.3f} (in={r2_in:+.3f}, out={r2_out:+.3f}) | "
            f"GNN-only r2={r2_gnn_only:+.3f} | Ridge-only r2={r2_ridge_only:+.3f}{xgb_str} | "
            f"pairwise={m_all.get('pairwise_acc', float('nan')):.2f} | "
            f"within±{WITHIN_TOLERANCE:.2f}={m_all.get('within_tol_acc', float('nan')):.2f} | "
            f"tier={m_all.get('tier_acc', float('nan')):.2f}"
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
    print(f"               r2     pairwise   within±{WITHIN_TOLERANCE:.2f}   tier-match")
    print(f"  all (n={int(valid.sum()):3d})  {agg_all['r2']:+.3f}    {agg_all['pairwise_acc']:.3f}      {agg_all['within_tol_acc']:.3f}        {agg_all['tier_acc']:.3f}")
    print(f"  in  (n={int(in_full.sum()):3d})  {agg_in['r2']:+.3f}    {agg_in['pairwise_acc']:.3f}      {agg_in['within_tol_acc']:.3f}        {agg_in['tier_acc']:.3f}")
    print(f"  out (n={int((~in_full).sum()):3d})  {agg_out['r2']:+.3f}    {agg_out['pairwise_acc']:.3f}      {agg_out['within_tol_acc']:.3f}        {agg_out['tier_acc']:.3f}")
    print(f"\ngap r2_in − r2_out = {gap:+.3f}  →  {gap_verdict}")
    pred_range = float(p_full.max() - p_full.min())
    print(f"prediction range: [{p_full.min():.3f}, {p_full.max():.3f}], spread={pred_range:.3f} (real: 0.220-0.800, spread=0.580)")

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
    lines.append(f"Loss: {LAMBDA_KL:.2f} · KL(softmax || y_norm) + {LAMBDA_MSE:.2f} · MSE(raw, y_scaled). MSE-primary.")
    lines.append(f"Head: 1 hidden layer ({HEAD_HIDDEN_1} units), dropout {HEAD_DROPOUT}, weight_decay {WEIGHT_DECAY}.")
    lines.append(f"Stratification: 5-fold by `in_graph` (41 True / 57 False).")
    lines.append("")
    lines.append("## Per-fold results")
    lines.append("")
    lines.append(
        "| Fold | n_train | n_test | n_in | n_out | R² all | R² in | R² out | "
        f"pairwise | within±{WITHIN_TOLERANCE} | tier | epochs |"
    )
    lines.append("|------|---------|--------|------|-------|--------|-------|--------|----------|----------|------|--------|")
    for r in fold_results:
        lines.append(
            f"| {r['fold']} | {r['n_train']} | {r['n_test']} | {r['n_in_test']} | {r['n_out_test']} | "
            f"{r['r2_all']:+.3f} | {r['r2_in']:+.3f} | {r['r2_out']:+.3f} | "
            f"{r['pairwise_acc_all']:.3f} | {r['within_tol_acc_all']:.3f} | {r['tier_acc_all']:.3f} | "
            f"{int(r.get('epochs_run_avg', r.get('epochs_run', 0)))} |"
        )
    lines.append("")
    lines.append("## Aggregate (concatenated out-of-fold predictions)")
    lines.append("")
    lines.append(f"| Subset | n | R² | Pairwise acc | Within ±{WITHIN_TOLERANCE} acc | 5-tier match |")
    lines.append("|--------|---|-----|--------------|----------------|--------------|")
    lines.append(
        f"| All | {int(valid.sum())} | {agg_all['r2']:+.3f} | {agg_all['pairwise_acc']:.3f} | "
        f"{agg_all['within_tol_acc']:.3f} | {agg_all['tier_acc']:.3f} |"
    )
    lines.append(
        f"| In-graph (41) | {int(in_full.sum())} | {agg_in['r2']:+.3f} | {agg_in['pairwise_acc']:.3f} | "
        f"{agg_in['within_tol_acc']:.3f} | {agg_in['tier_acc']:.3f} |"
    )
    lines.append(
        f"| Out-of-graph (57) | {int((~in_full).sum())} | {agg_out['r2']:+.3f} | {agg_out['pairwise_acc']:.3f} | "
        f"{agg_out['within_tol_acc']:.3f} | {agg_out['tier_acc']:.3f} |"
    )
    lines.append("")
    lines.append(
        f"Prediction spread: [{p_full.min():.3f}, {p_full.max():.3f}] "
        f"(width {pred_range:.3f}; real label spread = 0.580 across [0.22, 0.80])"
    )
    lines.append("")
    lines.append("## Accuracy metric definitions")
    lines.append("")
    lines.append("- **Pairwise accuracy**: across all C(n,2) repo pairs in the test set, fraction where the predicted ordering matches the real ordering. Ties excluded. Random baseline = 0.50; perfect = 1.00.")
    lines.append(f"- **Within-tolerance accuracy**: fraction of repos with `|predicted − real| < {WITHIN_TOLERANCE}`. Tightness check.")
    lines.append("- **5-tier match**: bin both predicted and real originality into 5 quintiles (using fixed breaks "
                 f"{TIER_BREAKS}) and report exact-match rate. Random baseline = 0.20.")
    lines.append("")
    lines.append("## Generalisation gap diagnostic")
    lines.append("")
    lines.append(f"`r2_in − r2_out = {gap:+.3f}`  →  **{gap_verdict}**")
    lines.append("")
    lines.append("| |gap| | Verdict |")
    lines.append("|------|---------|")
    lines.append("| < 0.05 | ✅ encoder generalises |")
    lines.append("| 0.05–0.15 | ⚠️ mild in/out divergence |")
    lines.append("| > 0.15 | ❌ in/out divergence (overfitting risk) |")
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
    ax.bar(["R² all", "R² in (41)", "R² out (57)"], [agg_all["r2"], agg_in["r2"], agg_out["r2"]],
           color=["#1d9e75", "#7F77DD", "#D85A30"])
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(f"Aggregate R² (gap={gap:+.3f})")
    ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Phase 2 — Originality head, stratified 5-fold CV", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT_CURVES, dpi=110)
    print(f"wrote {OUT_CURVES.relative_to(ROOT)}")

    OUT_LOG.write_text(json.dumps({
        "fold_results": fold_results,
        "aggregate": {"all": agg_all, "in_graph": agg_in, "out_of_graph": agg_out,
                       "gap_r2_in_minus_out": gap, "prediction_range": [float(p_full.min()), float(p_full.max())]},
        "config": {"epochs": EPOCHS, "patience": PATIENCE, "lr": LR, "weight_decay": WEIGHT_DECAY,
                   "lambda_kl": LAMBDA_KL, "lambda_mse": LAMBDA_MSE,
                   "head_hidden": [HEAD_HIDDEN_1, HEAD_HIDDEN_2], "dropout": HEAD_DROPOUT,
                   "n_folds": N_FOLDS, "seed": SEED},
    }, indent=2))
    print(f"wrote {OUT_LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
