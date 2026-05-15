"""
gnn_api.py  –  Flask backend for GNN Repository Ranking
Run with:  python gnn_api.py
Endpoint:  POST /api/gnn/train   (JSON body: { "csv_path": "..." } or raw CSV rows)
           GET  /api/gnn/status
"""

import os
import io
import json
import threading
import traceback
import random
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Allow requests from React dev server

# ── Shared training state ──────────────────────────────────────────────────────
_state = {
    "status": "idle",          # idle | training | done | error
    "progress": 0,             # 0-100
    "log": [],                 # list of log strings streamed to UI
    "results": None,           # final ranking payload
    "error": None,
}
_lock = threading.Lock()

def _log(msg: str):
    print(msg)
    with _lock:
        _state["log"].append(msg)


def _set_status(status: str, progress: int = None):
    with _lock:
        _state["status"] = status
        if progress is not None:
            _state["progress"] = progress


# ── GNN training routine (runs in background thread) ──────────────────────────
def run_gnn(df: pd.DataFrame):
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.data import Data
        from torch_geometric.nn import SAGEConv, GCNConv, GATConv
        from torch_geometric.utils import to_undirected, add_self_loops
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder, StandardScaler

        SEED = 42
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log(f"Using device: {DEVICE}")

        # ── 1. Preprocess ──────────────────────────────────────────────────────
        _set_status("training", 5)
        _log(f"Loaded {len(df)} rows, {df.shape[1]} columns")

        # Normalise column names
        df.columns = [c.strip().lower() for c in df.columns]

        required = {"repo_a", "repo_b", "choice", "multiplier"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")

        df["choice"]     = pd.to_numeric(df["choice"],     errors="coerce").fillna(1).astype(int)
        df["multiplier"] = pd.to_numeric(df["multiplier"], errors="coerce").fillna(1.0).astype(float)

        # Strip GitHub URLs to owner/repo
        for col in ("repo_a", "repo_b"):
            df[col] = df[col].str.extract(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)", expand=False).fillna(df[col])
            df[col] = df[col].str.strip()

        if "juror" not in df.columns:
            df["juror"] = "unknown"

        all_repos = pd.concat([df["repo_a"], df["repo_b"]]).unique()
        repo_enc  = LabelEncoder().fit(all_repos)
        NUM_NODES = len(all_repos)
        _log(f"Total unique repos (nodes): {NUM_NODES}")

        df["node_a"]  = repo_enc.transform(df["repo_a"])
        df["node_b"]  = repo_enc.transform(df["repo_b"])
        df["winner"]  = df.apply(lambda r: r["node_a"] if r["choice"] == 1 else r["node_b"], axis=1)
        df["loser"]   = df.apply(lambda r: r["node_b"] if r["choice"] == 1 else r["node_a"], axis=1)
        df["log_mult"] = np.log1p(df["multiplier"])

        # ── 2. Node features ───────────────────────────────────────────────────
        _set_status("training", 15)
        _log("Building node features …")

        feat = np.zeros((NUM_NODES, 8), dtype=np.float32)
        for _, row in df.iterrows():
            w, l = int(row["winner"]), int(row["loser"])
            lm   = row["log_mult"]
            feat[w, 0] += 1;  feat[w, 2] += lm
            feat[l, 1] += 1;  feat[l, 3] += lm

        feat[:, 2] = np.where(feat[:, 0] > 0, feat[:, 2] / feat[:, 0], 0)
        feat[:, 3] = np.where(feat[:, 1] > 0, feat[:, 3] / feat[:, 1], 0)

        for nid in range(NUM_NODES):
            mask = (df["node_a"] == nid) | (df["node_b"] == nid)
            jc   = df.loc[mask]
            feat[nid, 4] = jc["juror"].nunique()
            won  = jc["winner"] == nid
            if won.sum() > 0:
                feat[nid, 6] = jc.loc[won, "log_mult"].std()
            opponents = jc.loc[~won, "winner"].unique()
            if len(opponents) > 0:
                feat[nid, 7] = np.mean(feat[opponents, 0])

        total = feat[:, 0] + feat[:, 1]
        feat[:, 5] = np.where(total > 0, feat[:, 0] / total, 0.5)
        feat = np.nan_to_num(feat, nan=0.0)
        feat = StandardScaler().fit_transform(feat)
        x    = torch.tensor(feat, dtype=torch.float)

        # ── 3. Graph edges ─────────────────────────────────────────────────────
        _set_status("training", 25)
        _log("Building graph …")

        edge_dict = {}
        for _, row in df.iterrows():
            key = (int(row["winner"]), int(row["loser"]))
            edge_dict.setdefault(key, []).append(row["log_mult"])

        src_list, dst_list, w_list = [], [], []
        for (s, d), ws in edge_dict.items():
            src_list.append(s); dst_list.append(d)
            hm = len(ws) / sum(1.0/w for w in ws) if all(w > 0 for w in ws) else float(np.mean(ws))
            w_list.append(hm)

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr  = torch.tensor(w_list,               dtype=torch.float).unsqueeze(1)
        edge_index_undir, edge_attr_undir = to_undirected(edge_index, edge_attr, num_nodes=NUM_NODES, reduce="mean")
        edge_index_undir, edge_attr_undir = add_self_loops(edge_index_undir, edge_attr_undir, fill_value=0.1, num_nodes=NUM_NODES)
        graph_data = Data(x=x, edge_index=edge_index_undir, edge_attr=edge_attr_undir, num_nodes=NUM_NODES)
        _log(f"Graph: {graph_data.num_nodes} nodes, {graph_data.num_edges} edges")

        # ── 4. Train / val / test split ────────────────────────────────────────
        labels = df["choice"].apply(lambda c: 1 if c == 1 else 0).values
        pairs  = list(zip(df["node_a"].values, df["node_b"].values, labels))
        train_pairs, test_pairs = train_test_split(pairs, test_size=0.2,  random_state=SEED)
        train_pairs, val_pairs  = train_test_split(train_pairs, test_size=0.15, random_state=SEED)

        def to_tensors(p):
            a = torch.tensor([x[0] for x in p], dtype=torch.long)
            b = torch.tensor([x[1] for x in p], dtype=torch.long)
            y = torch.tensor([x[2] for x in p], dtype=torch.float)
            return a, b, y

        tr_a, tr_b, tr_y = to_tensors(train_pairs)
        va_a, va_b, va_y = to_tensors(val_pairs)
        te_a, te_b, te_y = to_tensors(test_pairs)
        _log(f"Split — train:{len(tr_y)}  val:{len(va_y)}  test:{len(te_y)}")

        # ── 5. Model definition ────────────────────────────────────────────────
        class RepoGNN(nn.Module):
            def __init__(self, in_ch, hidden=64, out=32, layers=3, dropout=0.3):
                super().__init__()
                self.dropout = dropout
                self.convs, self.bns, self.residuals = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
                dims = [in_ch] + [hidden] * (layers - 1) + [out]
                for i in range(layers):
                    self.convs.append(SAGEConv(dims[i], dims[i+1]))
                    self.bns.append(nn.BatchNorm1d(dims[i+1]))
                    self.residuals.append(nn.Linear(dims[i], dims[i+1]) if dims[i] != dims[i+1] else nn.Identity())
                self.rank_head = nn.Sequential(
                    nn.Linear(out * 2, 64), nn.ReLU(), nn.Dropout(dropout),
                    nn.Linear(64, 32),      nn.ReLU(),
                    nn.Linear(32, 1)
                )
                self.score_head = nn.Sequential(nn.Linear(out, 16), nn.ReLU(), nn.Linear(16, 1))

            def encode(self, x, edge_index):
                h = x
                for conv, bn, res in zip(self.convs, self.bns, self.residuals):
                    h_new = F.dropout(F.relu(bn(conv(h, edge_index))), p=self.dropout, training=self.training)
                    h = h_new + res(h)
                return h

            def forward(self, x, edge_index, a, b):
                h = self.encode(x, edge_index)
                scores = self.score_head(h).squeeze(-1)
                ea, eb = h[a], h[b]
                logit  = self.rank_head(torch.cat([ea, eb], dim=-1)).squeeze(-1)
                return torch.sigmoid(logit), scores

        # ── 6. Training loop ───────────────────────────────────────────────────
        EPOCHS = 200
        model  = RepoGNN(in_ch=x.shape[1]).to(DEVICE)
        opt    = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
        sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=12, factor=0.6, min_lr=1e-5)

        gx  = graph_data.x.to(DEVICE)
        gei = graph_data.edge_index.to(DEVICE)
        tr_a, tr_b, tr_y = tr_a.to(DEVICE), tr_b.to(DEVICE), tr_y.to(DEVICE)
        va_a, va_b, va_y = va_a.to(DEVICE), va_b.to(DEVICE), va_y.to(DEVICE)
        te_a, te_b, te_y = te_a.to(DEVICE), te_b.to(DEVICE), te_y.to(DEVICE)

        best_val_acc, best_state, no_improve = 0.0, None, 0
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        _log("Training started …")
        _set_status("training", 30)

        for epoch in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad()
            prob, _ = model(gx, gei, tr_a, tr_b)
            loss = F.binary_cross_entropy(prob, tr_y)
            loss.backward(); opt.step()

            model.eval()
            with torch.no_grad():
                tr_p, _ = model(gx, gei, tr_a, tr_b)
                va_p, _ = model(gx, gei, va_a, va_b)
                def metrics(p, y):
                    acc = ((p >= 0.5).float() == y).float().mean().item()
                    l   = F.binary_cross_entropy(p, y * 0.9 + 0.05).item()
                    return l, acc
                tr_loss, tr_acc = metrics(tr_p, tr_y)
                va_loss, va_acc = metrics(va_p, va_y)

            sched.step(va_loss)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(va_acc)

            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve   = 0
            else:
                no_improve += 1

            # Progress: 30 → 90 over EPOCHS
            pct = 30 + int((epoch / EPOCHS) * 60)
            _set_status("training", pct)

            if epoch % 20 == 0 or epoch == 1:
                _log(f"Epoch {epoch:03d} | TrainLoss:{tr_loss:.4f} Acc:{tr_acc:.4f} | ValLoss:{va_loss:.4f} Acc:{va_acc:.4f}")

            if no_improve >= 30:
                _log(f"Early stopping at epoch {epoch}")
                break

        # ── 7. Test & rank ─────────────────────────────────────────────────────
        _set_status("training", 92)
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            te_p, _ = model(gx, gei, te_a, te_b)
            te_loss  = F.binary_cross_entropy(te_p, te_y * 0.9 + 0.05).item()
            te_acc   = ((te_p >= 0.5).float() == te_y).float().mean().item()
            _, all_scores = model(gx, gei, tr_a, tr_b)

        _log(f"Test Loss:{te_loss:.4f}  Test Acc:{te_acc:.4f}")

        all_scores_cpu = all_scores.cpu().numpy()
        ranked_ids     = np.argsort(-all_scores_cpu)
        ranked_repos   = repo_enc.inverse_transform(ranked_ids)

        ranking = []
        for rank, (rid, repo) in enumerate(zip(ranked_ids, ranked_repos), 1):
            ranking.append({
                "rank":  rank,
                "repo":  repo,
                "score": round(float(all_scores_cpu[rid]), 4),
            })

        _log(f"\nTop 15:")
        for r in ranking[:15]:
            _log(f"  {r['rank']:2d}. {r['repo'].split('/')[-1]:<35s} score={r['score']:.4f}")

        with _lock:
            _state["results"] = {
                "ranking":  ranking,
                "history":  history,
                "test_acc": round(te_acc, 4),
                "test_loss": round(te_loss, 4),
                "num_nodes": NUM_NODES,
                "num_edges": len(edge_dict),
            }
        _set_status("done", 100)
        _log("✅ Training complete.")

    except Exception as exc:
        tb = traceback.format_exc()
        _log(f"ERROR: {exc}\n{tb}")
        with _lock:
            _state["status"] = "error"
            _state["error"]  = str(exc)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/api/gnn/status", methods=["GET"])
def status():
    with _lock:
        return jsonify(dict(_state))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/api/gnn/train", methods=["POST"])
def train():
    """
    Accepts either:
      - multipart/form-data with a CSV file field named 'file'
      - application/json with { "rows": [...] }  (array of comparison objects)
    """
    with _lock:
        if _state["status"] == "training":
            return jsonify({"error": "Training already in progress"}), 409
        _state.update({"status": "idle", "progress": 0, "log": [], "results": None, "error": None})

    try:
        if "file" in request.files:
            f = request.files["file"]
            df = pd.read_csv(io.StringIO(f.read().decode("utf-8")))
        elif request.is_json:
            payload = request.get_json()
            rows    = payload.get("rows", [])
            if not rows:
                return jsonify({"error": "No rows provided"}), 400
            df = pd.DataFrame(rows)
        else:
            return jsonify({"error": "Send a CSV file or JSON rows"}), 400

        _set_status("training", 1)
        t = threading.Thread(target=run_gnn, args=(df,), daemon=True)
        t.start()
        return jsonify({"message": "Training started"}), 202

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/gnn/predict", methods=["POST"])
def predict():
    """
    Not yet wired to a live model instance (model lives in the training thread).
    Returns a placeholder — extend as needed once you add model persistence.
    """
    return jsonify({"error": "Predict endpoint available after training; extend gnn_api.py to cache the model."}), 501


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    app.run(host="0.0.0.0", port=port, debug=False)
