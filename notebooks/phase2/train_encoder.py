"""Phase 2 — pre-train the GraphSAGE encoder on criticality.

Builds the 50-node criticality graph from notebooks/merged_data.csv with
the canonical 8 features from gnn_api.py:99-127, trains a GraphSAGE encoder
+ a throwaway pairwise ranking head on Bradley-Terry BCE for 80 epochs,
and saves only the encoder's state_dict to encoder_base.pt.

The encoder learned here is consumed by train_originality.py with the
augmented 98-node graph; Hamilton et al.'s (2017) inductive guarantee is
what lets the same SAGEConv aggregation generalise to new (out-of-graph)
nodes once they're connected via similarity edges.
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
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import add_self_loops, to_undirected

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "notebooks" / "phase2"
MERGED_DATA = ROOT / "notebooks" / "merged_data.csv"
OUT_ENC = PHASE2 / "encoder_base.pt"
OUT_LOG = PHASE2 / "encoder_train_log.json"
OUT_SCALER = PHASE2 / "encoder_scaler.pt"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
SEED = 42
EPOCHS = 80
PATIENCE = 25


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


class GraphSAGEEncoder(nn.Module):
    """Mirror of gnn_api.py:170-200 (encoder portion only)."""

    def __init__(self, in_ch: int = 8, hidden: int = 64, out: int = 32, layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.residuals = nn.ModuleList()
        dims = [in_ch] + [hidden] * (layers - 1) + [out]
        for i in range(layers):
            self.convs.append(SAGEConv(dims[i], dims[i + 1]))
            self.bns.append(nn.BatchNorm1d(dims[i + 1]))
            self.residuals.append(
                nn.Linear(dims[i], dims[i + 1]) if dims[i] != dims[i + 1] else nn.Identity()
            )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for conv, bn, res in zip(self.convs, self.bns, self.residuals):
            h_new = F.dropout(F.relu(bn(conv(h, edge_index))), p=self.dropout, training=self.training)
            h = h_new + res(h)
        return h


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


def build_criticality_graph() -> tuple[Data, list[str], np.ndarray, list[tuple[int, int, int]]]:
    """Build 50-node criticality graph + pairwise comparison list. Returns
    (graph_data, repos, scaler_mean, scaler_scale, pairs)."""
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

    # 8-feature matrix — exact replay of gnn_api.py:99-127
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

    # Edges: aggregate winner→loser, weight=harmonic mean of log_mult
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

    binary_choice = [1 if c == 1 else 0 for c in choices]
    pairs = list(zip([int(a) for a in node_a], [int(b) for b in node_b], binary_choice))

    return data, repos, scaler, pairs


def main() -> None:
    PHASE2.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    graph, repos, scaler, pairs = build_criticality_graph()
    print(f"graph: {graph.num_nodes} nodes, {graph.num_edges} edges, x.shape={tuple(graph.x.shape)}")
    print(f"pairs: {len(pairs)} comparisons")

    # 80/15/5 split
    train_pairs, test_pairs = train_test_split(pairs, test_size=0.15, random_state=SEED)
    train_pairs, val_pairs = train_test_split(train_pairs, test_size=0.176, random_state=SEED)  # 0.85 * 0.176 ≈ 0.15

    def to_tensors(p: list[tuple[int, int, int]]):
        a = torch.tensor([t[0] for t in p], dtype=torch.long)
        b = torch.tensor([t[1] for t in p], dtype=torch.long)
        y = torch.tensor([t[2] for t in p], dtype=torch.float)
        return a, b, y

    tr_a, tr_b, tr_y = to_tensors(train_pairs)
    va_a, va_b, va_y = to_tensors(val_pairs)
    te_a, te_b, te_y = to_tensors(test_pairs)
    print(f"split — train:{len(tr_y)} val:{len(va_y)} test:{len(te_y)}")

    encoder = GraphSAGEEncoder(in_ch=8, hidden=64, out=32, layers=3, dropout=0.3).to(device)
    head = PairwiseHead(embed_dim=32, hidden=32).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=12, factor=0.6, min_lr=1e-5)

    gx = graph.x.to(device)
    gei = graph.edge_index.to(device)
    tr_a, tr_b, tr_y = tr_a.to(device), tr_b.to(device), tr_y.to(device)
    va_a, va_b, va_y = va_a.to(device), va_b.to(device), va_y.to(device)
    te_a, te_b, te_y = te_a.to(device), te_b.to(device), te_y.to(device)

    best_val_acc = 0.0
    best_state = None
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        head.train()
        opt.zero_grad()
        emb = encoder(gx, gei)
        prob = head(emb[tr_a], emb[tr_b])
        loss = F.binary_cross_entropy(prob, tr_y)
        loss.backward()
        opt.step()

        encoder.eval()
        head.eval()
        with torch.no_grad():
            emb = encoder(gx, gei)
            tr_p = head(emb[tr_a], emb[tr_b])
            va_p = head(emb[va_a], emb[va_b])

            def metrics(p, y):
                acc = ((p >= 0.5).float() == y).float().mean().item()
                # label-smoothed BCE for stability with 0/1 targets
                bce = F.binary_cross_entropy(p, y * 0.9 + 0.05).item()
                return bce, acc

            tr_loss, tr_acc = metrics(tr_p, tr_y)
            va_loss, va_acc = metrics(va_p, va_y)

        sched.step(va_loss)
        history.append(
            {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
             "val_loss": va_loss, "val_acc": va_acc, "lr": opt.param_groups[0]["lr"]}
        )
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} | tr loss={tr_loss:.4f} acc={tr_acc:.3f} | val loss={va_loss:.4f} acc={va_acc:.3f}")
        if no_improve >= PATIENCE:
            print(f"early stop at epoch {epoch} (patience {PATIENCE})")
            break

    encoder.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    encoder.eval()
    head.eval()
    with torch.no_grad():
        emb = encoder(gx, gei)
        te_p = head(emb[te_a], emb[te_b])
        te_loss = F.binary_cross_entropy(te_p, te_y * 0.9 + 0.05).item()
        te_acc = ((te_p >= 0.5).float() == te_y).float().mean().item()
    print(f"\nbest val acc: {best_val_acc:.3f}")
    print(f"test loss={te_loss:.4f} acc={te_acc:.3f}")

    torch.save(encoder.state_dict(), OUT_ENC)
    OUT_LOG.write_text(json.dumps({
        "history": history,
        "best_val_acc": best_val_acc,
        "test_acc": te_acc,
        "test_loss": te_loss,
        "epochs_run": history[-1]["epoch"],
        "num_nodes": graph.num_nodes,
        "num_edges": int(graph.num_edges),
    }, indent=2))
    # Save the StandardScaler so train_originality can apply it to the augmented graph if needed
    torch.save({"mean": scaler.mean_, "scale": scaler.scale_}, OUT_SCALER)

    print(f"\nwrote {OUT_ENC.relative_to(ROOT)}")
    print(f"wrote {OUT_LOG.relative_to(ROOT)}")
    print(f"wrote {OUT_SCALER.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
