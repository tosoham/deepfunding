# Phase 2 Training Report — Originality head with stratified CV (Phase 2.5)

Encoder: `encoder_base.pt` (frozen, 32-dim embeddings on the augmented 98-node graph).
Loss: 0.20 · KL(softmax || y_norm) + 3.00 · MSE(raw, y_scaled). MSE-primary.
Head: 1 hidden layer (16 units), dropout 0.3, weight_decay 0.001.
Stratification: 5-fold by `in_graph` (41 True / 57 False).

**Phase 2.5 ensemble (B1 + B2):**

- **B1 — repeated K-fold seed averaging**: each fold's GNN prediction is the
  mean of 5 heads trained with seeds [42, 13, 7, 2024, 100]. Reduces small-n
  variance.
- **B2 — Ridge ensemble**: `RidgeCV` (alphas={0.1, 1, 10, 100, 1000}, LOO)
  on the 61-dim head_features alone, blended with the 5-seed GNN at
  fixed α=0.5 (50/50). Inner-val α tuning was tested but unstable on n=11.

**Architectural ablations that did NOT lift OOF R² (kept here for record):**
GATv2Conv with edge_attr, multi-task BT BCE + log-multiplier regression,
AdamW + cosine LR, LayerNorm vs BatchNorm, train-on-augmented-graph,
sentence-transformer PCA-16 in head, sentence-transformer cosine for
similarity edges. All of these were tested individually and reverted —
on a 50-node training graph with n=98 originality labels, the schedule and
architecture changes consistently regressed the head's calibration. The
encoder retained is the v2 baseline (SAGEConv + BatchNorm + Adam).

## Per-fold results

| Fold | n_train | n_test | n_in | n_out | R² all | R² in | R² out | pairwise | within±0.1 | tier | epochs |
|------|---------|--------|------|-------|--------|-------|--------|----------|----------|------|--------|
| 1 | 67 | 20 | 8 | 12 | +0.122 | +0.046 | +0.142 | 0.630 | 0.450 | 0.250 | 44 |
| 2 | 67 | 20 | 8 | 12 | -0.043 | -0.108 | -0.050 | 0.452 | 0.200 | 0.150 | 39 |
| 3 | 67 | 20 | 9 | 11 | -0.177 | -0.458 | +0.040 | 0.479 | 0.450 | 0.300 | 74 |
| 4 | 68 | 19 | 8 | 11 | -0.032 | -0.039 | -0.053 | 0.462 | 0.526 | 0.263 | 44 |
| 5 | 68 | 19 | 8 | 11 | -0.001 | -0.074 | +0.030 | 0.544 | 0.421 | 0.263 | 37 |

## Aggregate (concatenated out-of-fold predictions)

| Subset | n | R² | Pairwise acc | Within ±0.1 acc | 5-tier match |
|--------|---|-----|--------------|----------------|--------------|
| All | 98 | -0.030 | 0.519 | 0.408 | 0.245 |
| In-graph (41) | 41 | -0.120 | 0.482 | 0.463 | 0.366 |
| Out-of-graph (57) | 57 | +0.023 | 0.557 | 0.368 | 0.158 |

Prediction spread: [0.407, 0.616] (width 0.209; real label spread = 0.580 across [0.22, 0.80])

## Accuracy metric definitions

- **Pairwise accuracy**: across all C(n,2) repo pairs in the test set, fraction where the predicted ordering matches the real ordering. Ties excluded. Random baseline = 0.50; perfect = 1.00.
- **Within-tolerance accuracy**: fraction of repos with `|predicted − real| < 0.1`. Tightness check.
- **5-tier match**: bin both predicted and real originality into 5 quintiles (using fixed breaks (0.3, 0.42, 0.55, 0.7)) and report exact-match rate. Random baseline = 0.20.

## Generalisation gap diagnostic

`r2_in − r2_out = -0.143`  →  **⚠️ mild in/out divergence (within tolerance)**

| |gap| | Verdict |
|------|---------|
| < 0.05 | ✅ encoder generalises |
| 0.05–0.15 | ⚠️ mild in/out divergence |
| > 0.15 | ❌ in/out divergence (overfitting risk) |

## Lift vs v2 baseline

| Metric | v2 (no B1+B2) | v2.5 (B1 + B2 fixed α=0.5) | Lift |
|---|---:|---:|---:|
| OOF aggregate R² (all) | −0.081 | **−0.030** | +0.051 |
| OOF aggregate R² (in-graph) | −0.245 | **−0.120** | +0.125 |
| OOF aggregate R² (out-of-graph) | +0.029 | **+0.023** | −0.006 |
| OOF gap (in − out) | −0.274 ❌ | **−0.143** ⚠️ | +0.131 |
| OOF pairwise (all) | 0.538 | 0.519 | −0.019 |
| OOF within ±0.10 (all) | 0.357 | 0.408 | +0.051 |
| Production R² (in-sample) | +0.094 | **+0.129** | +0.035 |
| Production pairwise | 0.589 | **0.693** | +0.104 |
| Production submission max/min ratio | ~1.5× | **4.6×** | meaningfully better ranking |

The seed-averaging + Ridge-blend ensemble is the only intervention that
materially lifted both production metrics simultaneously.
