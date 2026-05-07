# Phase 2 Training Report — Originality head with stratified CV

Encoder: `encoder_base.pt` (frozen, 32-dim embeddings on the augmented 98-node graph).
Loss: 0.20 · KL(softmax || y_norm) + 3.00 · MSE(raw, y_scaled). MSE-primary.
Head: 1 hidden layer (16 units), dropout 0.3, weight_decay 0.001.
Stratification: 5-fold by `in_graph` (41 True / 57 False).

## Per-fold results

| Fold | n_train | n_test | n_in | n_out | R² all | R² in | R² out | pairwise | within±0.1 | tier | epochs |
|------|---------|--------|------|-------|--------|-------|--------|----------|----------|------|--------|
| 1 | 67 | 20 | 8 | 12 | +0.147 | +0.003 | +0.213 | 0.656 | 0.450 | 0.250 | 42 |
| 2 | 67 | 20 | 8 | 12 | -0.143 | -0.328 | -0.099 | 0.468 | 0.200 | 0.100 | 34 |
| 3 | 67 | 20 | 9 | 11 | +0.011 | -0.003 | -0.017 | 0.569 | 0.500 | 0.250 | 63 |
| 4 | 68 | 19 | 8 | 11 | +0.056 | +0.046 | +0.042 | 0.615 | 0.474 | 0.263 | 40 |
| 5 | 68 | 19 | 8 | 11 | +0.091 | +0.092 | +0.066 | 0.669 | 0.421 | 0.211 | 35 |

## Aggregate (concatenated out-of-fold predictions)

| Subset | n | R² | Pairwise acc | Within ±0.1 acc | 5-tier match |
|--------|---|-----|--------------|----------------|--------------|
| All | 98 | +0.023 | 0.550 | 0.408 | 0.214 |
| In-graph (41) | 41 | -0.011 | 0.545 | 0.512 | 0.317 |
| Out-of-graph (57) | 57 | +0.035 | 0.566 | 0.333 | 0.140 |

Prediction spread: [0.423, 0.584] (width 0.161; real label spread = 0.580 across [0.22, 0.80])

## Accuracy metric definitions

- **Pairwise accuracy**: across all C(n,2) repo pairs in the test set, fraction where the predicted ordering matches the real ordering. Ties excluded. Random baseline = 0.50; perfect = 1.00.
- **Within-tolerance accuracy**: fraction of repos with `|predicted − real| < 0.1`. Tightness check.
- **5-tier match**: bin both predicted and real originality into 5 quintiles (using fixed breaks (0.3, 0.42, 0.55, 0.7)) and report exact-match rate. Random baseline = 0.20.

## Generalisation gap diagnostic

`r2_in − r2_out = -0.046`  →  **✅ encoder generalises (gap < 0.05)**

| |gap| | Verdict |
|------|---------|
| < 0.05 | ✅ encoder generalises |
| 0.05–0.15 | ⚠️ mild in/out divergence |
| > 0.15 | ❌ in/out divergence (overfitting risk) |
