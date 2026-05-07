# Phase 2 Training Report — Originality head with stratified CV

Encoder: `encoder_base.pt` (frozen, 32-dim embeddings on the augmented 98-node graph).
Loss: 0.20 · KL(softmax || y_norm) + 3.00 · MSE(raw, y_scaled). MSE-primary.
Head: 1 hidden layer (16 units), dropout 0.3, weight_decay 0.001.
Stratification: 5-fold by `in_graph` (41 True / 57 False).

## Per-fold results

| Fold | n_train | n_test | n_in | n_out | R² all | R² in | R² out | pairwise | within±0.1 | tier | epochs |
|------|---------|--------|------|-------|--------|-------|--------|----------|----------|------|--------|
| 1 | 67 | 20 | 8 | 12 | +0.124 | +0.029 | +0.156 | 0.640 | 0.450 | 0.250 | 42 |
| 2 | 67 | 20 | 8 | 12 | -0.159 | -0.289 | -0.141 | 0.441 | 0.200 | 0.100 | 34 |
| 3 | 67 | 20 | 9 | 11 | -0.005 | -0.020 | -0.034 | 0.511 | 0.400 | 0.200 | 63 |
| 4 | 68 | 19 | 8 | 11 | +0.081 | +0.051 | +0.087 | 0.633 | 0.474 | 0.263 | 40 |
| 5 | 68 | 19 | 8 | 11 | +0.097 | +0.070 | +0.094 | 0.692 | 0.474 | 0.263 | 35 |

## Aggregate (concatenated out-of-fold predictions)

| Subset | n | R² | Pairwise acc | Within ±0.1 acc | 5-tier match |
|--------|---|-----|--------------|----------------|--------------|
| All | 98 | +0.019 | 0.552 | 0.398 | 0.214 |
| In-graph (41) | 41 | -0.006 | 0.534 | 0.439 | 0.293 |
| Out-of-graph (57) | 57 | +0.025 | 0.568 | 0.368 | 0.158 |

Prediction spread: [0.441, 0.575] (width 0.134; real label spread = 0.580 across [0.22, 0.80])

## Accuracy metric definitions

- **Pairwise accuracy**: across all C(n,2) repo pairs in the test set, fraction where the predicted ordering matches the real ordering. Ties excluded. Random baseline = 0.50; perfect = 1.00.
- **Within-tolerance accuracy**: fraction of repos with `|predicted − real| < 0.1`. Tightness check.
- **5-tier match**: bin both predicted and real originality into 5 quintiles (using fixed breaks (0.3, 0.42, 0.55, 0.7)) and report exact-match rate. Random baseline = 0.20.

## Generalisation gap diagnostic

`r2_in − r2_out = -0.031`  →  **✅ encoder generalises (gap < 0.05)**

| |gap| | Verdict |
|------|---------|
| < 0.05 | ✅ encoder generalises |
| 0.05–0.15 | ⚠️ mild in/out divergence |
| > 0.15 | ❌ in/out divergence (overfitting risk) |
