# Phase 2 Training Report — Originality head with stratified CV

Encoder: `encoder_base.pt` (frozen, 32-dim embeddings on the augmented 98-node graph).
Loss: KL(softmax || y_norm) + 0.3 · MSE(raw, y_scaled).
Stratification: 5-fold by `in_graph` (41 True / 57 False).

## Per-fold results

| Fold | n_train | n_test | n_in | n_out | R² all | R² in | R² out | epochs |
|------|---------|--------|------|-------|--------|-------|--------|--------|
| 1 | 67 | 20 | 8 | 12 | -0.131 | -0.203 | -0.124 | 64 |
| 2 | 67 | 20 | 8 | 12 | -0.063 | -0.299 | +0.005 | 21 |
| 3 | 67 | 20 | 9 | 11 | -0.253 | -0.686 | +0.105 | 134 |
| 4 | 68 | 19 | 8 | 11 | -0.027 | -0.029 | -0.054 | 52 |
| 5 | 68 | 19 | 8 | 11 | +0.048 | +0.124 | -0.038 | 21 |

## Aggregate (concatenated out-of-fold predictions)

| Subset | n | R² |
|--------|---|-----|
| All | 98 | -0.081 |
| In-graph (41 expected) | 41 | -0.202 |
| Out-of-graph (57 expected) | 57 | -0.005 |

## Generalisation gap diagnostic

`r2_in − r2_out = -0.197`  →  **✅ encoder generalises to out-of-graph 57**

| Gap | Verdict |
|-----|---------|
| < 0.05 | ✅ encoder generalises |
| 0.05–0.15 | ⚠️ mild in-graph advantage |
| > 0.15 | ❌ overfitting in-graph 41 |
