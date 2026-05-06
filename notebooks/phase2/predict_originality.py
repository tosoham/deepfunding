"""Phase 2 — production inference.

Re-trains the originality head on all 98 labels with the hparams that
won in train_originality.py CV (no holdout). Produces:
  - originality_gnn.csv: per-repo predicted/actual/residual
  - submission.csv: 98 rows, parent="ethereum", weights summing to 1.0

The same loss is used as in train_originality.py: KL primary + MSE auxiliary.
A small inner validation slice is held out only for early stopping.
"""

import re
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_encoder import GraphSAGEEncoder
from train_originality import (
    HEAD_DROPOUT,
    HEAD_HIDDEN_1,
    HEAD_HIDDEN_2,
    INNER_VAL_FRAC,
    LABEL_MAX,
    LABEL_MIN,
    LAMBDA_MSE,
    LR,
    OriginalityHead,
    PATIENCE,
    SEED,
    WEIGHT_DECAY,
    EPOCHS,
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
    encoder = GraphSAGEEncoder(in_ch=data.x.shape[1], hidden=64, out=32, layers=3, dropout=0.3).to(device)
    encoder.load_state_dict(torch.load(ENCODER, map_location=device))
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    with torch.no_grad():
        embeddings = encoder(data.x.to(device), data.edge_index.to(device)).cpu().numpy()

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

    head = OriginalityHead(
        embed_dim=embeddings.shape[1], feat_dim=feat_dim,
        hidden1=HEAD_HIDDEN_1, hidden2=HEAD_HIDDEN_2, dropout=HEAD_DROPOUT,
    ).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-6)

    emb_t = torch.tensor(embeddings, dtype=torch.float, device=device)
    hf_t = torch.tensor(head_features, dtype=torch.float, device=device)
    y_t = torch.tensor(label_arr, dtype=torch.float, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    y_norm_train = y_t[train_t] / y_t[train_t].sum()
    y_scaled_train = (y_t[train_t] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)
    y_norm_val = y_t[val_t] / y_t[val_t].sum()
    y_scaled_val = (y_t[val_t] - LABEL_MIN) / (LABEL_MAX - LABEL_MIN)

    best_val = float("inf")
    best_state = None
    no_improve = 0
    for epoch in range(1, EPOCHS + 1):
        head.train()
        opt.zero_grad()
        raw = head(emb_t[train_t], hf_t[train_t])
        w = F.softmax(raw, dim=0)
        L = F.kl_div(w.log().clamp(min=-15), y_norm_train, reduction="batchmean") + \
            LAMBDA_MSE * F.mse_loss(raw, y_scaled_train)
        L.backward()
        opt.step()

        head.eval()
        with torch.no_grad():
            raw_v = head(emb_t[val_t], hf_t[val_t])
            wv = F.softmax(raw_v, dim=0)
            val_loss = float(
                (F.kl_div(wv.log().clamp(min=-15), y_norm_val, reduction="batchmean")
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
            print(f"early stop at epoch {epoch}, best val={best_val:.4f}")
            break

    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.no_grad():
        raw_all = head(emb_t, hf_t).cpu().numpy()
    pred_originality = raw_all * (LABEL_MAX - LABEL_MIN) + LABEL_MIN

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
    print(f"wrote {OUT_PRED.relative_to(ROOT)}  (MAE = {mae:.4f})")

    # submission.csv: softmax across 98, sums to 1
    weights = np.exp(raw_all - raw_all.max())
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
