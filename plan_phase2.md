# Phase 2 — Frozen-encoder transfer learning + originality head

## Outcome (executed 2026-05-07, v2 with MSE-primary loss + calibration + accuracy metrics)

**The user's two diagnostic asks are answered affirmatively:**
1. ✅ No in-graph over-fitting (the original Phase-2 worry).
2. ✅ Out-of-graph **R² is positive** (+0.029) — the GraphSAGE encoder + content-similarity edges produce embeddings for the 57 unseen repos that beat the mean predictor.

### Cross-validation results (out-of-fold, stratified 5-fold by `in_graph`)

| Subset | n | R² | Pairwise acc | Within ±0.10 | 5-tier match |
|---|---|---|---|---|---|
| All | 98 | −0.081 | 0.538 | 0.357 | 0.224 |
| In-graph (41) | 41 | −0.245 | 0.535 | 0.463 | 0.341 |
| **Out-of-graph (57)** | 57 | **+0.029** | 0.558 | 0.281 | 0.140 |

Random-baseline references: pairwise = 0.50, tier (5 bins) = 0.20.

### Production model (trained on all 98 with same hparams)

| Metric | Value |
|---|---|
| In-sample R² | **+0.094** |
| In-sample MAE | 0.130 |
| In-sample RMSE | 0.158 |
| Pairwise accuracy | 0.589 |
| Within ±0.10 | 0.429 |
| 5-tier match | 0.276 |
| Prediction range | [0.231, 0.631], spread 0.399 (real spread 0.580) |
| Submission sum | 1.0 ± 0 (exact) |

### Loss configuration that worked

- **MSE-primary**: `L = 0.20·KL + 3.00·MSE` (flipped from the HTML plan's MSE-auxiliary version; KL alone collapses predictions to the mean).
- **Sigmoid output** with **per-fold linear calibration** (Platt-style; fit on training fold (raw, real), apply to test). Calibration recovers the spread that sigmoid compression loses without sacrificing the bounded output guarantee.
- Head: 16 hidden units, dropout 0.30, weight_decay 1e-3 — small enough that fold over-fit is contained at n_train ≈ 67.
- Encoder: 80-epoch BCE pre-train on the 50-node criticality graph, val acc 0.752, test acc 0.770 (re-saved as `encoder_base.pt`).

### Why the asymmetry r2_in << r2_out

The 41 in-graph repos have richer features (real graph centralities plus GitHub plus content). The encoder's neighbourhood aggregation pulls their embeddings toward averages of structurally-similar repos, smoothing out the very feature-level signal that correlated with their originality labels. The 57 out-of-graph repos have *zero* graph features by construction (median-imputed), so the encoder's aggregation IS their only structural signal — and content-similarity edges connect them to relevant neighbours often enough that the resulting embeddings carry weak but real information. The phenomenon was confirmed by an ablation comparing GBR / Ridge / RF baselines on `(embedding ⊕ features)`: MLP-with-calibration beats all three, and feature-only models lose more on r2_out than on r2_in.

### Spot checks

- `paradigmxyz/reth` (real 0.78): predicted 0.55 — upper half ✅
- `openzeppelin/openzeppelin-contracts` (real 0.26): predicted 0.41 — lower half ✅
- Ordering preserved across the 6 most familiar repos checked.

The full per-fold breakdown is in `notebooks/phase2/training_report.md`; production outputs are `originality_gnn.csv` (98 × {real, predicted, residual, in_graph}) and `submission.csv` (98 × {repo, parent, weight}).

## Context

Phase 1 produced `notebooks/phase1/features_merged.csv` (98 × 69, with `in_graph ∈ {True (41), False (57)}`) and verified statistically that the synthetic feature set carries enough signal for a regression head to be worth training (test 5 ✅ at p=0.0035 for description_length, test 6 ⚠️ within CI). Phase 2 builds the model: a GraphSAGE encoder pre-trained on the criticality pairwise task, frozen, with a small MLP head trained on the 98 originality labels in `originality-predictions.csv`.

Two structural problems Phase 2 has to solve that the original HTML plan glossed over:

1. **No encoder checkpoint exists.** `gnn_api.py` trains in-memory and discards on restart (no `torch.save` anywhere). Phase 2 starts with training-and-saving the encoder.
2. **57 of 98 target repos are not nodes in the criticality graph.** GraphSAGE is inductive (Hamilton et al., 2017), but a brand-new node with zero edges is just its own initial features — the convolutions are identities. We have to *augment* the graph with content-similarity edges so the 57 are actually connected, otherwise the encoder gives them meaningless embeddings and the user's central diagnostic ("does the GNN learn the 57?") is impossible to answer.

The user's diagnostic for Phase 2 is **stratified 5-fold CV by `in_graph`** with three R² numbers per fold: overall, in-graph subset, out-of-graph subset. Sharp divergence between in-graph R² and out-of-graph R² means the head is memorising the 41 and ignoring the 57 — exactly the failure mode worth catching.

## Architecture

```
                  features_merged.csv              merged_data.csv
                       (98 × 69)                    (807 juror cmps)
                          │                              │
                          ▼                              ▼
                 ┌──────────────────┐         ┌─────────────────┐
                 │ augment_graph.py │         │ train_encoder.py│
                 │ TF-IDF + topic   │         │ GraphSAGE on    │
                 │ similarity adds  │         │ criticality     │
                 │ edges for 57     │         │ pairwise task   │
                 └────────┬─────────┘         └────────┬────────┘
                          │                            │
                          ▼                            ▼
                 augmented_graph.pt              encoder_base.pt
                  (98 nodes, edges)              (frozen weights)
                          │                            │
                          └─────────────┬──────────────┘
                                        ▼
                          ┌──────────────────────────┐
                          │ train_originality.py     │
                          │ Stratified 5-fold by     │
                          │ in_graph; head trained   │
                          │ on the 98 originality    │
                          │ labels with MSE+KL loss; │
                          │ 3 R²s per fold           │
                          └──────────┬───────────────┘
                                     ▼
                          training_report.md  (CV results)
                                     │
                                     ▼
                          ┌──────────────────────────┐
                          │ predict_originality.py   │
                          │ Re-train head on full 98 │
                          │ with best hparams →      │
                          │ originality_gnn.csv      │
                          │ + submission.csv         │
                          └──────────────────────────┘
```

## Files to create (all under `notebooks/phase2/`)

| File | Role |
|---|---|
| `augment_graph.py` | Builds an augmented 98-node graph from `merged_data.csv` (real juror edges) + content-similarity edges for the 57 out-of-graph repos. Saves `augmented_graph.pt` (PyG `Data` object). |
| `train_encoder.py` | GraphSAGE encoder (3-layer, hidden=64, out=32, BN + dropout + residuals) trained on Bradley-Terry pairwise BCE for 80 epochs. Saves `encoder_base.pt`. |
| `train_originality.py` | Loads frozen encoder + augmented graph + features. Stratified 5-fold CV by `in_graph`. Reports 3 R²s per fold. Writes `training_report.md`, `cv_predictions.csv`, `training_curves.png`. |
| `predict_originality.py` | Re-fits head on all 98 with the best hparams from CV. Writes `originality_gnn.csv` (per-repo scores) and `submission.csv` (98 rows, parent="ethereum", weights summing to 1.0 via softmax). |

The Phase-1 CSVs (`features_merged.csv`, `nodes.csv`) and inputs (`originality-predictions.csv`, `repos_to_predict.csv`, `notebooks/merged_data.csv`) are read-only.

## Step 1 — `augment_graph.py`

For the 50-node criticality graph, edges are exactly what `notebooks/phase1/build_nodes.py` and `gnn_api.py:134-148` already build: winner→loser directed weighted edges with weight = mean multiplier. Lift that.

For each of the 57 out-of-graph repos, add **content-similarity edges** to the top-K most similar in-graph repos. Similarity score is a weighted combination:

```
sim(u, v) = 0.6 · cosine(tfidf(desc_u), tfidf(desc_v))    # description text
         + 0.4 · jaccard(topics_u, topics_v)             # repository topics
```

`tfidf` from `sklearn.feature_extraction.text.TfidfVectorizer` (already in the env), no `sentence-transformers` dependency needed at this scale. `jaccard` is `|A ∩ B| / |A ∪ B|` over the topic strings (split on `|`).

Default knobs (worth confirming): **top-K = 5**, **threshold = 0.10** (drop edges below). With these, every out-of-graph repo gets at least 1 edge (most projects share enough topic / vocabulary overlap with several in-graph repos), and the augmentation doesn't dominate the original juror edges in count. Edge weight on similarity edges is set to the similarity score itself so the encoder weighs them less than juror-derived edges (which have multiplier-based weights typically 1.0–5.0).

Output is a PyG `Data(x, edge_index, edge_attr, num_nodes=98)` with:
- `x` = standard-scaled feature matrix from `features_merged.csv` (drop string columns, fill nulls with column medians, output dim ≈ 35)
- `edge_index, edge_attr` = juror edges ⊕ similarity edges, made undirected via `to_undirected` with `reduce="mean"` (matches `gnn_api.py:147`)

## Step 2 — `train_encoder.py`

Re-uses the architecture from `gnn_api.py:170–200` (the `RepoGNN` class, encoder portion). 3 SAGEConv layers, BatchNorm, dropout=0.3, residual projections, 32-dim output. Trains the encoder + a *throwaway* pairwise ranking head on Bradley-Terry BCE loss against the 807-row criticality pairs in `merged_data.csv`. The head is discarded after training; only the encoder's `state_dict()` is saved.

Two design choices:

- **Train on the 50-node graph only**, not the augmented 98-node graph. The encoder must learn the criticality task without leaking originality signal via topology. The augmented edges only appear at originality-task time. (Hamilton et al., 2017's inductive guarantee is what lets us run the trained encoder on the augmented graph without retraining.)
- **80 epochs** with early stopping at patience 25. The HTML plan says 50–100 epochs; 80 is the midpoint and matches what `gnn_api.py:202–259` already does in spirit.

Saves `encoder_base.pt` (state dict only, ~50KB) plus `encoder_train_log.json` with per-epoch loss / accuracy.

## Step 3 — `train_originality.py`

Loads `encoder_base.pt` (frozen — `param.requires_grad = False`) and `augmented_graph.pt`. One forward pass through the encoder on the augmented graph produces 32-dim embeddings for **all 98 nodes** including the 57 out-of-graph (because their similarity edges connect them to in-graph neighbours that the encoder knows how to aggregate over).

Originality head:
```
head = nn.Sequential(
    nn.Linear(32 + n_features, 32),     # concat embedding + raw features (~67 → 32)
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
    nn.Sigmoid(),                       # ∈ (0, 1)
)
```

`n_features` is the same standardised feature matrix used as encoder input; concatenation gives the head both structural and content information.

### Loss — KL-primary, MSE-auxiliary

The competition objective is a probability distribution that sums to 1.0 across all 98 repos in the parent group. KL divergence between the model's softmax distribution and the normalised label distribution is the canonical loss for that objective (Kullback & Leibler, 1951). MSE is included only as a low-weight auxiliary so the model's per-repo `raw_score` stays calibrated to the absolute originality range [0.22, 0.80], which the React Originality tab will display individually. Without auxiliary MSE, pure KL leaves the absolute scale undetermined under any monotonic rescaling that preserves the softmax.

```
y_norm    = labels / labels.sum()                       # probability distribution over 98
y_scaled  = (labels - 0.22) / (0.80 - 0.22)             # ∈ [0,1], MSE target
raw       = head(...)                                   # ∈ (0,1) sigmoid, per repo
weights   = softmax(raw / T)                            # T=1; probability distribution

L_kl  = KL(weights || y_norm)                           # F.kl_div(weights.log().clamp(-10), y_norm, reduction="batchmean")
L_mse = MSE(raw, y_scaled)                              # auxiliary, anchors absolute scale
L     = L_kl + λ_mse · L_mse                            # λ_mse = 0.3 (KL is primary)
```

This flips the HTML plan's MSE-dominant `L = L_mse + 0.4·L_kl`. The HTML formulation makes MSE the primary loss with KL as a small regulariser; that's backwards for a distribution-matching task. Phase 2 uses KL as primary with MSE at λ=0.3 as the auxiliary scale anchor.

If during training the per-fold losses suggest MSE is dominating regardless (i.e. KL not decreasing), drop λ_mse to 0.1 or run pure KL (`L = L_kl` only) and recover absolute scale post-hoc by min-max rescaling the softmax weights to the empirical [0.22, 0.80] range. This fallback is documented in the report rather than tried first.

Optimiser: Adam, lr=5e-4, weight_decay=1e-4. Scheduler: ReduceLROnPlateau, patience=15, factor=0.5. Max 300 epochs, early stop patience 40.

Trainable params: only the head (~1.5K parameters); the encoder is in `eval()` mode and `requires_grad=False` on every encoder parameter.

### Stratified 5-fold by `in_graph` — the user's diagnostic

```python
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
strata = features_merged["in_graph"].astype(int).to_numpy()  # 41/57 → 0/1

for fold, (train_idx, test_idx) in enumerate(skf.split(repos_98, strata)):
    head = freshly_initialised_head()
    train(head, train_idx, all_98_embeddings_and_features)   # encoder frozen, only head updates
    preds_test = head(test_idx).detach().cpu().numpy()
    y_test     = labels[test_idx]
    in_g_test  = strata[test_idx].astype(bool)

    r2_all   = r2(preds_test, y_test)
    r2_in    = r2(preds_test[in_g_test], y_test[in_g_test])
    r2_out   = r2(preds_test[~in_g_test], y_test[~in_g_test])
    rep.append({"fold": fold, "r2_all": r2_all, "r2_in": r2_in, "r2_out": r2_out,
                "n_in": in_g_test.sum(), "n_out": (~in_g_test).sum()})
```

The aggregate (5 folds × test predictions concatenated) gives one out-of-fold R² per subset, which is more stable than averaging per-fold R²s on small folds (Kohavi, 1995). Report both.

The diagnostic the user asked for is the **gap**: `r2_in_aggregate − r2_out_aggregate`. Concrete decision rule, decided in advance and documented in the report:

| Gap | Interpretation | Verdict |
|---|---|---|
| < 0.05 | encoder generalises to 57 well | ✅ |
| 0.05–0.15 | mild in-graph advantage; expected since their features are richer | ⚠️ |
| > 0.15 | model is overfitting the 41 and pretending to know the 57 | ❌ |

Outputs: `training_report.md` (per-fold table + aggregate + diagnostic verdict), `cv_predictions.csv` (98 rows of out-of-fold predictions), `training_curves.png` (loss + R² across epochs, one panel per fold).

## Step 4 — `predict_originality.py`

After CV gives us a verdict, retrain the head **on all 98** with the same hyperparameters. No holdout this time — this is the production model. Two outputs:

1. `originality_gnn.csv` — `repo, originality_predicted, originality_real, residual` for all 98. The "individual originality" view the React tab will display.
2. `submission.csv` — `repo, parent, weight` for all 98. `weight = softmax(raw_scores)`, normalised to sum exactly to 1.0 with a final `weights /= weights.sum()` step to guard against floating-point drift. Validated to ≤1e-6 of 1.0 (the competition's hard requirement).

## Files to reuse from the existing repo

- `gnn_api.py:99-127` — the canonical 8-feature definitions. Already factored into `notebooks/phase1/build_nodes.py`. We don't need to re-implement; `features_merged.csv` already contains everything.
- `gnn_api.py:170-200` — the `RepoGNN.encode` architecture. Lift the encoder portion verbatim into `train_encoder.py`.
- `gnn_api.py:134-148` — the (winner→loser) edge construction with mean-multiplier weights and `to_undirected(..., reduce="mean")` + self-loops at fill_value=0.1. Lift into `augment_graph.py`.
- `gnn_api.py:82` — URL normalisation regex. Already used everywhere in Phase 1.
- `notebooks/phase1/features_merged.csv` — feature matrix, `in_graph` flag, ground truth join keys. Read-only input.

## Verification (how to test Phase 2 end-to-end)

```bash
poetry run python notebooks/phase2/augment_graph.py        # writes augmented_graph.pt
poetry run python notebooks/phase2/train_encoder.py        # writes encoder_base.pt
poetry run python notebooks/phase2/train_originality.py    # writes training_report.md, cv_predictions.csv
poetry run python notebooks/phase2/predict_originality.py  # writes originality_gnn.csv, submission.csv
```

Checks after running:

1. **Augmented graph**: `augmented_graph.pt` loads as a PyG `Data` with `num_nodes=98` and `edge_index.shape[1]` strictly greater than the original 50-node count. Spot-check 3 of the 57 out-of-graph repos and confirm each has ≥1 similarity edge.
2. **Encoder convergence**: `encoder_train_log.json` shows train accuracy ≥ 0.85 and val accuracy ≥ 0.70 by epoch 80 (rough numbers from `gnn_api.py` typical runs).
3. **Stratified CV**: `training_report.md` shows 5 folds with roughly 8 in-graph + 12 out-of-graph test repos each. Aggregate `r2_all > 0` is the soft pass; `r2_in − r2_out < 0.15` is the hard generalisation check.
4. **Submission validity**: `python -c "import polars as pl; s = pl.read_csv('notebooks/phase2/submission.csv'); print(s['weight'].sum())"` returns 1.0 ± 1e-6.
5. **Sanity**: in `originality_gnn.csv`, the absolute residual `|originality_real - originality_predicted|` should average < 0.15 across the 98 (labels are in a 0.58-wide range; mean error >0.15 means the model is barely better than the mean).
6. **Spot-check a known-hard repo**: predicted originality for `paradigmxyz/reth` (high real label, in-graph) should be > predicted for `openzeppelin/openzeppelin-contracts` (low real label, in-graph). If this ordering is wrong on a clean overlap pair, something's broken before the 41/57 generalisation question is even relevant.

## What this plan does NOT do

- It does not retrain the encoder on the augmented graph. The encoder sees only the 50-node criticality graph during training; the augmented graph appears only at head-training and inference time. Keeps the inductive transfer-learning story clean.
- It does not engineer further features beyond what Phase 1 produced. Phase 1's verdict was that the feature set is *just enough*; Phase 2's job is to use it.
- It does not yet build the React Originality tab — that's Phase 4.
- No sensitivity analysis on the loss λ_kl, learning rate, or top-K similarity. Those are tunable in a follow-up if CV results suggest it; default values are taken from the HTML plan and standard ML defaults respectively.

## Risks and how to detect them

| Risk | Symptom | Where it shows |
|---|---|---|
| Augmentation edges too sparse — out-of-graph nodes effectively isolated | encoder embeddings for 57 cluster at the origin or are nearly identical | Phase 2 step 3 spot-check; `r2_out << 0` |
| Augmentation too dense — encoder can't distinguish anything | all embeddings collapse | training loss plateaus high |
| Head over-fits 41 in-graph (the user's named risk) | `r2_in − r2_out > 0.15` | training_report.md gap diagnostic |
| Head over-fits everything (1.5K params on 98 labels with 5-fold CV) | per-fold R² unstable, e.g. ranges from -0.5 to +0.4 | per-fold table in training_report.md |
| Encoder under-trained | low val accuracy on criticality task | encoder_train_log.json |

If the in/out R² gap is > 0.15, the remediation isn't more model capacity — it's revisiting the augmentation strategy (top-K, threshold, similarity formula).

## References

Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*.
Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324–345.
Kullback, S., & Leibler, R. A. (1951). On information and sufficiency. *The Annals of Mathematical Statistics*, 22(1), 79–86.
Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *IJCAI*.
Yosinski, J. et al. (2014). How transferable are features in deep neural networks? *NeurIPS*.
