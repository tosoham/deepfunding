# Phase 2.6 Training Report — Ridge + LightGBM ensemble with stratified 5-fold CV

Final blend: **0.50 Ridge + 0.50 LightGBM** on 70-dim head features.
Stratified 5-fold by `in_graph` (41 True / 57 False).
RidgeCV alphas: [0.1, 1.0, 10.0, 100.0, 1000.0], LOO-tuned per fold.
LGBM: depth=5, num_leaves=15, n_est=40, lr=0.05, min_child_samples=8.

## Per-fold results

| Fold | n_train | n_test | n_in | n_out | R² blend | R² in | R² out | Ridge-only | LGBM-only | pairwise | within±0.10 | tier |
|------|---------|--------|------|-------|----------|-------|--------|------------|-----------|----------|-------------|------|
| 1 | 78 | 20 | 8 | 12 | +0.082 | -0.028 | +0.123 | +0.058 | -0.076 | 0.603 | 0.500 | 0.200 |
| 2 | 78 | 20 | 8 | 12 | -0.165 | -0.365 | -0.115 | -0.055 | -0.334 | 0.473 | 0.200 | 0.150 |
| 3 | 78 | 20 | 9 | 11 | +0.082 | +0.055 | +0.068 | -0.006 | +0.117 | 0.601 | 0.400 | 0.150 |
| 4 | 79 | 19 | 8 | 11 | +0.111 | +0.162 | +0.033 | +0.006 | +0.179 | 0.686 | 0.474 | 0.263 |
| 5 | 79 | 19 | 8 | 11 | +0.092 | +0.036 | +0.113 | +0.005 | +0.137 | 0.663 | 0.474 | 0.211 |

## Aggregate (concatenated out-of-fold predictions)

| Subset | n | R² | Pairwise acc | Within ±0.1 | 5-tier match |
|--------|---|-----|--------------|----------------|--------------|
| All | 98 | +0.035 | 0.575 | 0.408 | 0.194 |
| In-graph (41) | 41 | +0.014 | 0.569 | 0.463 | 0.268 |
| Out-of-graph (57) | 57 | +0.037 | 0.592 | 0.368 | 0.140 |

Prediction spread: [0.415, 0.578] (width 0.163; real label spread = 0.580 across [0.22, 0.80])

## Generalisation gap diagnostic

`r²_in − r²_out = -0.022` → **✅ encoder generalises (gap < 0.05)**

| |gap| | Verdict |
|------|---------|
| < 0.05 | ✅ encoder generalises |
| 0.05–0.15 | ⚠️ mild in/out divergence |
| > 0.15 | ❌ in/out divergence (overfitting risk) |