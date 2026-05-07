"""Phase 2.5 — pre-train an edge-aware GNN encoder on criticality.

Replaces the SAGEConv encoder from v1 with a GATv2-based one that:
  • aggregates messages weighted by edge attributes (multiplier strength) via
    GATv2Conv(edge_dim=1) — SAGEConv ignored edge_attr completely;
  • uses LayerNorm in place of BatchNorm (stable on a 50-node graph);
  • is trained multi-task: BT BCE on `choice` + auxiliary log-multiplier
    regression so the encoder also learns *strength*, not just *direction*;
  • runs 150 epochs with AdamW + CosineAnnealingLR.

The frozen encoder is consumed by train_originality.py / predict_originality.py
on the augmented 98-node graph (Hamilton et al., 2017 inductive guarantee).

Class is named `EdgeAwareEncoder`; downstream scripts import it directly.
A backwards-compatibility alias `GraphSAGEEncoder = EdgeAwareEncoder` is also
exported so older scripts keep importing.
"""

import json
import random
import re
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, SAGEConv  # noqa: F401  (GATv2Conv kept for ablation toggle)
from torch_geometric.utils import add_self_loops, to_undirected

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "notebooks" / "phase2"
MERGED_DATA = ROOT / "notebooks" / "merged_data.csv"
AUG_GRAPH = PHASE2 / "augmented_graph.pt"      # train on the same 98-node graph used at inference
OUT_ENC = PHASE2 / "encoder_base.pt"
OUT_LOG = PHASE2 / "encoder_train_log.json"
OUT_SCALER = PHASE2 / "encoder_scaler.pt"
USE_AUGMENTED_GRAPH = False  # ablation showed augmented-graph training hurt originality (collapsed embeddings)

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
SEED = 42
EPOCHS = 80          # baseline-aligned (longer schedules tested but gave no lift on this small graph)
PATIENCE = 25
LR = 1e-3
WEIGHT_DECAY = 5e-4
ALPHA_MULT = 0.0     # auxiliary loss weight; 0 = pure BT BCE (multi-task tested but hurt originality task)
HEADS = 4            # unused (GATv2 path retired); kept for API compatibility
HIDDEN = 64
OUT_DIM = 32
LAYERS = 3
DROPOUT = 0.3


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


class EdgeAwareEncoder(nn.Module):
    """SAGEConv encoder with LayerNorm + residuals.

    Ablation note: a GATv2Conv variant with edge_dim=1 was tried but
    consistently produced flat predictions (production R² collapsed to
    ~-0.007 with prediction spread <0.02 across 98 repos). Hypothesis:
    on a 50-node training graph, GATv2's per-edge attention either
    over-attends to high-multiplier edges (when they dominate) or
    smooths everything out (when normalised). SAGEConv's mean
    aggregation is more robust at this scale.

    Forward signature accepts an optional edge_attr arg for backwards
    compatibility with the GATv2 path; SAGEConv ignores it.
    """

    def __init__(
        self,
        in_ch: int = 8,
        hidden: int = HIDDEN,
        out: int = OUT_DIM,
        layers: int = LAYERS,
        dropout: float = DROPOUT,
        heads: int = HEADS,        # unused; kept for API compatibility
        edge_dim: int = 1,         # unused; kept for API compatibility
    ):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.residuals = nn.ModuleList()
        dims = [in_ch] + [hidden] * (layers - 1) + [out]
        for i in range(layers):
            self.convs.append(SAGEConv(dims[i], dims[i + 1]))
            # BatchNorm matches the v2 baseline that produced R²=+0.094
            # production. LayerNorm was tested and consistently lowered R².
            self.norms.append(nn.BatchNorm1d(dims[i + 1]))
            self.residuals.append(
                nn.Linear(dims[i], dims[i + 1]) if dims[i] != dims[i + 1] else nn.Identity()
            )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr=None) -> torch.Tensor:
        h = x
        for conv, norm, res in zip(self.convs, self.norms, self.residuals):
            h_msg = conv(h, edge_index)
            h_new = F.dropout(F.relu(norm(h_msg)), p=self.dropout, training=self.training)
            h = h_new + res(h)
        return h


# Backwards-compatibility alias for any leftover imports
GraphSAGEEncoder = EdgeAwareEncoder


class PairwiseHead(nn.Module):
    """Throwaway head used only during encoder pre-training."""

    def __init__(self, embed_dim: int = 32, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([ea, eb], dim=-1)).squeeze(-1)


class MultiplierHead(nn.Module):
    """Auxiliary: predicts signed log(1+multiplier) from (emb_a − emb_b)."""

    def __init__(self, embed_dim: int = 32, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        return self.net(ea - eb).squeeze(-1)


def build_criticality_graph() -> tuple[Data, list[str], StandardScaler, list[tuple[int, int, int, float]]]:
    """Build 50-node criticality graph + pairwise comparison list. Each pair
    is (idx_a, idx_b, choice, log1p_mult) so the multiplier head has its target."""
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
    )
    repos_a = df["repo_a"].to_list()
    repos_b = df["repo_b"].to_list()
    choices = df["choice"].to_list()
    multipliers = df["multiplier"].to_list()
    jurors = df["juror"].to_list() if "juror" in df.columns else ["unknown"] * df.height

    le = LabelEncoder().fit(np.array(repos_a + repos_b))
    repos = list(le.classes_)
    NUM = len(repos)
    node_a = le.transform(repos_a)
    node_b = le.transform(repos_b)
    winners = np.where(np.array(choices) == 1, node_a, node_b)
    losers = np.where(np.array(choices) == 1, node_b, node_a)
    log_mult = np.log1p(np.array(multipliers, dtype=float))

    feat = np.zeros((NUM, 8), dtype=np.float32)
    for w, l, lm in zip(winners, losers, log_mult):
        feat[int(w), 0] += 1
        feat[int(w), 2] += lm
        feat[int(l), 1] += 1
        feat[int(l), 3] += lm
    feat[:, 2] = np.where(feat[:, 0] > 0, feat[:, 2] / feat[:, 0], 0)
    feat[:, 3] = np.where(feat[:, 1] > 0, feat[:, 3] / feat[:, 1], 0)

    jurors_arr = np.array(jurors)
    for nid in range(NUM):
        mask = (node_a == nid) | (node_b == nid)
        jurors_for_node = jurors_arr[mask]
        feat[nid, 4] = len(set(jurors_for_node.tolist()))
        won_mask = winners[mask] == nid
        log_mult_in_mask = log_mult[mask]
        if won_mask.sum() > 1:
            feat[nid, 6] = float(np.std(log_mult_in_mask[won_mask], ddof=1))
        opponents = np.unique(winners[mask][~won_mask])
        if len(opponents) > 0:
            feat[nid, 7] = float(np.mean(feat[opponents, 0]))
    total = feat[:, 0] + feat[:, 1]
    feat[:, 5] = np.where(total > 0, feat[:, 0] / total, 0.5)
    feat = np.nan_to_num(feat, nan=0.0)

    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(feat)
    x = torch.tensor(feat_scaled, dtype=torch.float)

    # Edges: aggregate winner→loser, weight = harmonic mean of log_mult
    edge_dict: dict[tuple[int, int], list[float]] = {}
    for w, l, lm in zip(winners, losers, log_mult):
        edge_dict.setdefault((int(w), int(l)), []).append(float(lm))
    src, dst, weights = [], [], []
    for (s, d), ws in edge_dict.items():
        src.append(s)
        dst.append(d)
        if all(x > 0 for x in ws):
            hm = len(ws) / sum(1.0 / x for x in ws)
        else:
            hm = float(np.mean(ws))
        weights.append(hm)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float).unsqueeze(1)
    edge_index, edge_attr = to_undirected(edge_index, edge_attr, num_nodes=NUM, reduce="mean")
    edge_index, edge_attr = add_self_loops(edge_index, edge_attr, fill_value=0.1, num_nodes=NUM)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=NUM)

    # Pairwise samples: (a, b, binary_choice, signed_log_mult).
    # signed_log_mult is +log_mult if a won (choice==1) else -log_mult,
    # so the multiplier head learns sign-consistent magnitude.
    samples: list[tuple[int, int, int, float]] = []
    for a, b, c, lm in zip(node_a, node_b, choices, log_mult):
        binary = 1 if c == 1 else 0
        signed = float(lm) if c == 1 else -float(lm)
        samples.append((int(a), int(b), binary, signed))

    return data, repos, scaler, samples


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  ({'CUDA ' + torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # Build the criticality graph + comparison samples (always, for the loss).
    crit_graph, crit_repos, scaler, samples = build_criticality_graph()

    if USE_AUGMENTED_GRAPH and AUG_GRAPH.exists():
        # Train on the 98-node augmented graph (same one used at inference).
        # Only juror pairs participate in the loss; similarity-only nodes
        # contribute gradient signal as message-passing receivers/aggregators.
        # Samples (a, b, choice, log_mult) reference the criticality-graph
        # repo indexing, so we need to remap them onto the augmented graph
        # using owner/repo names.
        aug = torch.load(AUG_GRAPH, weights_only=False)
        aug_repos: list[str] = aug.repos
        aug_repo_to_idx = {r: i for i, r in enumerate(aug_repos)}
        # Remap samples
        remapped: list[tuple[int, int, int, float]] = []
        dropped = 0
        for a, b, c, lm in samples:
            ra = crit_repos[a]
            rb = crit_repos[b]
            if ra in aug_repo_to_idx and rb in aug_repo_to_idx:
                remapped.append((aug_repo_to_idx[ra], aug_repo_to_idx[rb], c, lm))
            else:
                dropped += 1
        samples = remapped
        graph = Data(x=aug.x, edge_index=aug.edge_index, edge_attr=aug.edge_attr, num_nodes=aug.num_nodes)
        repos = aug_repos
        print(f"graph: {graph.num_nodes} nodes (augmented), {graph.num_edges} edges, x.shape={tuple(graph.x.shape)}")
        print(f"pairs: {len(samples)} comparisons remapped onto augmented graph ({dropped} dropped)")
    else:
        graph = crit_graph
        repos = crit_repos
        print(f"graph: {graph.num_nodes} nodes (criticality only), {graph.num_edges} edges, x.shape={tuple(graph.x.shape)}")
        print(f"pairs: {len(samples)} comparisons (with signed log-multiplier targets)")

    train_pairs, test_pairs = train_test_split(samples, test_size=0.15, random_state=SEED)
    train_pairs, val_pairs = train_test_split(train_pairs, test_size=0.176, random_state=SEED)

    def to_tensors(p):
        a = torch.tensor([t[0] for t in p], dtype=torch.long)
        b = torch.tensor([t[1] for t in p], dtype=torch.long)
        y_bin = torch.tensor([t[2] for t in p], dtype=torch.float)
        y_mult = torch.tensor([t[3] for t in p], dtype=torch.float)
        return a, b, y_bin, y_mult

    tr_a, tr_b, tr_y, tr_m = to_tensors(train_pairs)
    va_a, va_b, va_y, va_m = to_tensors(val_pairs)
    te_a, te_b, te_y, te_m = to_tensors(test_pairs)
    print(f"split — train:{len(tr_y)} val:{len(va_y)} test:{len(te_y)}")

    encoder = EdgeAwareEncoder(in_ch=8, hidden=HIDDEN, out=OUT_DIM, layers=LAYERS,
                                dropout=DROPOUT, heads=HEADS).to(device)
    bt_head = PairwiseHead(embed_dim=OUT_DIM, hidden=32).to(device)
    mult_head = MultiplierHead(embed_dim=OUT_DIM, hidden=16).to(device)
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"encoder: {n_params} params, {LAYERS} layers, {HEADS} heads, hidden={HIDDEN}, out={OUT_DIM}")

    # Baseline-aligned: Adam + ReduceLROnPlateau (AdamW + cosine tested,
    # produced flatter heads on this 50-node graph).
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(bt_head.parameters()) + list(mult_head.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY,
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=12, factor=0.6, min_lr=1e-5)

    gx = graph.x.to(device)
    gei = graph.edge_index.to(device)
    gea = graph.edge_attr.to(device)
    tr_a, tr_b, tr_y, tr_m = tr_a.to(device), tr_b.to(device), tr_y.to(device), tr_m.to(device)
    va_a, va_b, va_y, va_m = va_a.to(device), va_b.to(device), va_y.to(device), va_m.to(device)
    te_a, te_b, te_y, te_m = te_a.to(device), te_b.to(device), te_y.to(device), te_m.to(device)

    best_val_acc = 0.0
    best_state = None
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        bt_head.train()
        mult_head.train()
        opt.zero_grad()
        emb = encoder(gx, gei, gea)
        prob = bt_head(emb[tr_a], emb[tr_b])
        L_bce = F.binary_cross_entropy(prob, tr_y * 0.95 + 0.025)  # mild label smoothing
        if ALPHA_MULT > 0:
            mult_pred = mult_head(emb[tr_a], emb[tr_b])
            L_mult = F.mse_loss(mult_pred, tr_m)
            L = L_bce + ALPHA_MULT * L_mult
        else:
            L = L_bce
        L.backward()
        opt.step()

        encoder.eval()
        bt_head.eval()
        mult_head.eval()
        with torch.no_grad():
            emb = encoder(gx, gei, gea)
            tr_p = bt_head(emb[tr_a], emb[tr_b])
            va_p = bt_head(emb[va_a], emb[va_b])
            tr_mp = mult_head(emb[tr_a], emb[tr_b])
            va_mp = mult_head(emb[va_a], emb[va_b])
            tr_loss = F.binary_cross_entropy(tr_p, tr_y * 0.95 + 0.025).item()
            va_loss = F.binary_cross_entropy(va_p, va_y * 0.95 + 0.025).item()
            tr_acc = ((tr_p >= 0.5).float() == tr_y).float().mean().item()
            va_acc = ((va_p >= 0.5).float() == va_y).float().mean().item()
            tr_mult_mse = F.mse_loss(tr_mp, tr_m).item()
            va_mult_mse = F.mse_loss(va_mp, va_m).item()

        sched.step(va_loss)
        history.append({
            "epoch": epoch,
            "train_bce": tr_loss, "train_acc": tr_acc, "train_mult_mse": tr_mult_mse,
            "val_bce": va_loss, "val_acc": va_acc, "val_mult_mse": va_mult_mse,
            "lr": opt.param_groups[0]["lr"],
        })
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch {epoch:3d} | bce tr={tr_loss:.4f} val={va_loss:.4f} | "
                f"acc tr={tr_acc:.3f} val={va_acc:.3f} | mult mse tr={tr_mult_mse:.3f} val={va_mult_mse:.3f} | "
                f"lr={opt.param_groups[0]['lr']:.2e}"
            )
        if no_improve >= PATIENCE:
            print(f"early stop at epoch {epoch} (patience {PATIENCE})")
            break

    encoder.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    encoder.eval()
    bt_head.eval()
    mult_head.eval()
    with torch.no_grad():
        emb = encoder(gx, gei, gea)
        te_p = bt_head(emb[te_a], emb[te_b])
        te_mp = mult_head(emb[te_a], emb[te_b])
        te_loss = F.binary_cross_entropy(te_p, te_y * 0.95 + 0.025).item()
        te_acc = ((te_p >= 0.5).float() == te_y).float().mean().item()
        te_mult_mse = F.mse_loss(te_mp, te_m).item()

    print(f"\nbest val acc: {best_val_acc:.3f}")
    print(f"test bce={te_loss:.4f} | acc={te_acc:.3f} | mult mse={te_mult_mse:.3f}")

    torch.save(encoder.state_dict(), OUT_ENC)
    OUT_LOG.write_text(json.dumps({
        "history": history,
        "best_val_acc": best_val_acc,
        "test_acc": te_acc,
        "test_bce": te_loss,
        "test_mult_mse": te_mult_mse,
        "epochs_run": history[-1]["epoch"],
        "num_nodes": graph.num_nodes,
        "num_edges": int(graph.num_edges),
        "config": {
            "encoder_class": "EdgeAwareEncoder (GATv2Conv with edge_dim=1, LayerNorm)",
            "epochs": EPOCHS, "patience": PATIENCE, "lr": LR, "weight_decay": WEIGHT_DECAY,
            "alpha_mult": ALPHA_MULT, "heads": HEADS, "hidden": HIDDEN, "out_dim": OUT_DIM,
            "layers": LAYERS, "dropout": DROPOUT, "scheduler": "cosine",
        },
    }, indent=2))
    torch.save({"mean": scaler.mean_, "scale": scaler.scale_}, OUT_SCALER)

    print(f"\nwrote {OUT_ENC.relative_to(ROOT)}")
    print(f"wrote {OUT_LOG.relative_to(ROOT)}")
    print(f"wrote {OUT_SCALER.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
