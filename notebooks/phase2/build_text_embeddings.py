"""Phase 2.5 — sentence-transformer description embeddings.

Embeds the `description` column of features_merged.csv with `all-MiniLM-L6-v2`,
then PCA-compresses to 16 dims. The output is a (98, 16) float32 array stored
as `text_embeddings.npy` in row order matching features_merged.csv.

Empty / null descriptions are encoded as the empty string (the model returns a
stable, repeatable vector for "" so this acts as a soft "no signal" feature).
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "notebooks" / "phase1"
PHASE2 = ROOT / "notebooks" / "phase2"
FEATURES = PHASE1 / "features_merged.csv"
OUT = PHASE2 / "text_embeddings.npy"
OUT_RAW = PHASE2 / "text_embeddings_raw.npy"   # L2-normalised 384-dim, used for similarity edges

MODEL_NAME = "all-MiniLM-L6-v2"
PCA_DIM = 16
SEED = 42


def main() -> None:
    if not FEATURES.exists():
        sys.exit(f"missing {FEATURES.relative_to(ROOT)}; run Phase 1 first")

    feats = pl.read_csv(FEATURES)
    repos: list[str] = feats["repo"].to_list()
    descs: list[str] = [d if isinstance(d, str) else "" for d in feats["description"].to_list()]
    n_empty = sum(1 for d in descs if not d.strip())
    print(f"loaded {len(descs)} descriptions ({n_empty} empty)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    raw = model.encode(
        descs,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    print(f"raw embeddings: shape {raw.shape}, dtype {raw.dtype}")

    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    compressed = pca.fit_transform(raw)
    explained = float(pca.explained_variance_ratio_.sum())
    print(f"pca: {raw.shape[1]} → {PCA_DIM}, explained variance ratio = {explained:.3f}")

    if explained < 0.55:
        print(f"  WARNING: explained variance {explained:.3f} below 0.55 target — text signal may be over-compressed")

    np.save(OUT, compressed.astype(np.float32))
    print(f"wrote {OUT.relative_to(ROOT)}  shape={compressed.shape}, dtype=float32")
    print(f"  first repo: {repos[0]}, embedding[:4]={compressed[0, :4]}")

    # Also save the L2-normalised 384-dim embeddings for use as the
    # similarity signal in augment_graph.py (replaces TF-IDF cosine).
    np.save(OUT_RAW, raw.astype(np.float32))
    print(f"wrote {OUT_RAW.relative_to(ROOT)}  shape={raw.shape} (raw, L2-normalised)")


if __name__ == "__main__":
    main()
