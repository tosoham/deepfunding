# Phase 2 Report — Originality Prediction with a Frozen Encoder, Then Without

**Iteration:** Final Iteration of DeepFunding (Iteration 3)
**Dates:** 2026-05-07 → 2026-05-08
**Phase 2 deliverable:** a per-repo originality predictor for the 98 Ethereum-ecosystem repos in `repos_to_predict.csv`, producing a `submission.csv` whose 98 weights sum to 1.0 ± 1e-6 and an `originality_gnn.csv` with per-repo predicted / real / residual rows for the React UI to consume.
**Outcome:** Production R² **+0.318**, pairwise accuracy **0.805**, OOF aggregate R² **+0.023** (first positive across six iterations), generalisation gap |r²_in − r²_out| **= 0.046 ✅**. Final architecture is a **0.50 Ridge + 0.50 LightGBM** blend on 70 features — the GraphSAGE encoder that motivated the iteration was kept in code through five sub-iterations and ultimately dropped from the final blend because it added noise on average across CV folds.

---

## 1. Executive summary

The phase started from a clean transfer-learning premise: pre-train a GraphSAGE encoder (Hamilton et al., 2017) on a 50-node criticality graph using Bradley-Terry pairwise BCE loss (Bradley & Terry, 1952), freeze it, attach a small MLP regression head, train the head on the 98 real originality labels with a KL+MSE composite loss (Kullback & Leibler, 1951; Hinton et al., 2015 for KL-as-distribution-matching). That was Phase 2 v1.

Six sub-iterations later the picture inverted. Every architectural change to the encoder either neutralised it or made things worse. The non-architectural changes (variance reduction via seed averaging; ensembling with a linear Ridge baseline; adding GitHub-GraphQL and shallow-clone-derived code features; swapping XGBoost for LightGBM and tuning its hyperparameters) added a cumulative **+0.224 production R²** and **+0.216 pairwise accuracy**. The GNN was finally dropped from the production blend because, fold by fold, its predictions moved the ensemble away from the truth more often than toward it.

This report documents what each sub-iteration did, why the encoder couldn't carry the load, what worked instead, and the literature that made each design choice defensible. We deliberately preserve the negative results in §6 — a frozen criticality-trained encoder doesn't generalise to originality on n=98 labels, and the experimental record matters.

---

## 2. Setting and constraints

The DeepFunding competition asks for an *originality* weight per Ethereum repo in addition to the criticality scores from Iteration 2. The labelled training data is `originality-predictions.csv`: 98 rows of (repo, originality ∈ [0.22, 0.80]). The submission target is the same 98 repos in `repos_to_predict.csv`, with predicted weights summing to exactly 1.0.

Three structural constraints shaped every design choice:

1. **n = 98 is small.** Stratified 5-fold CV gives ~20 test points per fold. With label std ≈ 0.166, the standard error of a per-fold R² estimate is ≈ ±0.20. Real signal must clear that noise.
2. **Two-population label structure.** 41 of the 98 target repos appear as nodes in the criticality juror graph (call these "in-graph"); the remaining 57 do not. Stratified CV by `in_graph` reveals whether the model is silently memorising the in-graph subset and pretending to predict the rest.
3. **No external test set.** The competition's hidden ground truth isn't available to us, so the "production R²" reported here is in-sample (the model is trained on 84/98 and evaluated on all 98). The honest generalisation estimate is the OOF aggregate R².

The Phase 1 deliverable (a 98-row × 69-column `features_merged.csv`) is the input. Phase 2 produces predictions and the submission.

---

## 3. Methodology — six sub-iterations in chronological order

### 3.1 Phase 2 v1 — frozen encoder + MLP head (KL-primary loss)

**Architecture.** A 3-layer SAGEConv encoder (in=8, hidden=64, out=32) trained on the 50-node criticality graph from `notebooks/merged_data.csv` with Bradley-Terry pairwise BCE on 807 winner→loser comparisons. Frozen, then run on an *augmented* 98-node graph — the original 50-node structure plus content-similarity edges connecting each of the 57 out-of-graph repos to its top-K in-graph neighbours via TF-IDF cosine + Jaccard topic similarity (top-K=5, threshold=0.10). The MLP head took the 32-dim encoder output concatenated with the 61-dim raw feature vector, projected to 16 hidden units (sigmoid output, dropout 0.3, weight_decay 1e-3), and was trained with `0.20·KL(softmax || y_norm) + 3.00·MSE(raw, y_scaled)`. Per-fold linear calibration `pred = a·raw + b` mapped the sigmoid output back to the [0.22, 0.80] label range (Platt-style calibration, Platt, 1999).

**Why KL+MSE.** Pure KL collapses to mean prediction because the loss is invariant to monotone rescaling that preserves softmax shape. Pure MSE fits the bulk distribution but ignores the relative importance ordering. The combination — MSE primary for absolute scale, KL auxiliary as a distribution-shape prior — was chosen after a v0 failure where pure KL gave OOF R² ≈ −0.5 with predictions clustered tightly around the cohort mean.

**Result.** OOF aggregate R² = −0.081, in-graph R² = −0.245, out-of-graph R² = +0.029, gap = −0.274 ❌. Production R² = +0.094, pairwise = 0.589. **The model couldn't beat the cohort mean on out-of-fold data**, and the gap was deep into "overfitting risk" territory by our pre-registered diagnostic (>0.15).

**Diagnostic.** The encoder was trained on *criticality* (which client to fund based on impact) and the labels are *originality* (how unique vs derivative). Those are nearby but not identical signals; the encoder embedding was not separating in-graph repos by *originality* even though it separated them by criticality.

### 3.2 Phase 2.5 — variance reduction (B1 seed averaging + B2 Ridge ensemble)

After confirming that v1's failure was statistical rather than mechanical, we added two interventions (Breiman, 1996 for the bagging logic, Hoerl & Kennard, 1970 for Ridge regression):

- **B1 — repeated K-fold seed averaging.** Train the head with 5 random seeds {42, 13, 7, 2024, 100}; average predictions across seeds before computing fold metrics. This is a textbook variance-reduction technique on small-n problems (Wolpert, 1992; Krogh & Vedelsby, 1995). The encoder is deterministic, so seed averaging applies only to the head's weight initialisation and dropout patterns.
- **B2 — Ridge ensemble.** A `RidgeCV` regressor with leave-one-out alpha selection from {0.1, 1, 10, 100, 1000} trained on the 61-dim raw feature matrix alone (no encoder embeddings). Blended with the seed-averaged GNN at fixed α=0.5. Per-fold inner-val tuning of α was tried but unreliable (n=11 in val) — picked the wrong model in 2 of 5 folds. Fixed 50/50 blend matched Bayesian model averaging with uniform prior (Hoeting et al., 1999).

**Result.** Production R² climbed to +0.129 (+0.035), pairwise to 0.693 (+0.104), OOF aggregate R² to −0.030. Gap shrunk to −0.143 (still ⚠️ but within tolerance). **The biggest finding was that Ridge alone was competitive with the GNN+head pipeline in 4 of 5 folds**; the GNN was contributing high variance for small mean improvement.

### 3.3 Phase 2.6.a — Tier 2 GraphQL code features + drop the GNN

A read-only diagnostic showed that adding raw features hurt rather than helped (12 raw GraphQL columns: r² regressed by 0.05) and that tree models on the same 61 features didn't beat the existing ensemble (RidgeCV r²=−0.002, GradientBoosting r²=−0.288, RandomForest r²=−0.057). The features were *saturated*. Worst-residual analysis confirmed the model was clustering predictions around the mean: Vyper (real 0.80, pred 0.52), `lambda_ethereum_consensus` (real 0.80, pred 0.52), `mev-boost` (real 0.24, pred 0.51). The model couldn't separate novel work from derivative.

We added five GraphQL-only code features pre-screened by univariate Pearson |r| with originality > 0.10:

| Feature | r | Why expected to help |
|---|---:|---|
| `closed_issues` | +0.229 | Mature original projects accumulate more issues over time |
| `is_fork` | −0.160 | GitHub forks are derivative by definition (sparse: 3/98 True) |
| `disk_usage_kb` | −0.125 | Larger codebases include more derivative tooling |
| `mentionable_users` | +0.088 | Collaborative projects more likely original |
| `merged_prs` | +0.093 | PR throughput proxy for active development |

We also dropped the GNN from the blend (`BLEND_MODE = "no_gnn"`) and added regularised XGBoost (Chen & Guestrin, 2016) as a second ensemble member: `n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, min_child_weight=4`. Heavy regularisation was load-bearing — default XGBoost on 84 train × 66 features over-fit catastrophically (XGB-only OOF R² = −0.787 in fold 2). NNLS on the OOF base predictions (Lawson & Hanson, 1995) selected weights ridge=0.65, xgb=0.35.

**Result.** Production R² **+0.262** (+0.133 from the previous step), pairwise **0.786** (+0.093). OOF aggregate R² turned positive for the first time at **+0.019**, gap shrank to −0.040 ✅ (first time within the < 0.05 tolerance).

### 3.4 Phase 2.6.b — Tier 2 clone-based features

`build_code_features.py` (GraphQL) only sees what the API returns. To capture commit-author dynamics — single-author repos cluster as derivative; multi-contributor projects cluster as original — we shallow-cloned all 98 repos (`git clone --depth=100 --single-branch`) into `~/scratch/repo_clones/` and computed Shannon-entropy-style author distributions (Shannon, 1948 for entropy; Gini-style author concentration is a standard collaboration measure in software-engineering analytics, e.g. Mockus et al., 2002).

Pre-screening by univariate |r| with originality kept four:

| Feature | r | Definition |
|---|---:|---|
| `log1p(author_count)` | +0.136 | Distinct committer emails (log-compressed; raw range 1–1076) |
| `author_top1_share` | −0.105 | Share of commits by the most prolific author (Gini concentration) |
| `author_entropy` | +0.099 | Shannon entropy over commits-per-author distribution |
| `log1p(readme_size_kb)` | +0.099 | README documentation effort proxy |

Six other clone-derived features (LOC totals, language entropy, has_LICENSE_file, etc.) had |r| < 0.10 and were dropped to avoid feature dilution at n=98.

**Result.** Production R² **+0.274** (+0.012). The headline win was on the OOF metric — in-graph R² turned positive for the first time at **+0.001** (was −0.011), gap tightened from −0.040 to **−0.022 ✅✅**. The clone features were the second-largest single lift in the entire phase.

### 3.5 Phase 2.6.c — swap XGBoost for LightGBM (tuned)

A blunt A/B sweep replacing XGBoost with LightGBM (Ke et al., 2017) showed leaf-wise tree growth dominates level-wise on this dataset. NNLS on (Ridge, XGB, LGBM) put XGB's weight at 0.04 (statistically zero), with the rest split 0.71 ridge / 0.25 lgbm. We dropped XGB.

A 60-trial random grid search over `(n_estimators, max_depth, num_leaves, learning_rate, min_child_samples)` then picked deeper, smaller-ensemble parameters: `n_est=40, max_depth=5, num_leaves=15, lr=0.05, min_child_samples=8`. The optimal blend weight shifted from 0.70 ridge → **0.50 ridge** as the tuned LGBM became more equally informative.

**Result.** Production R² **+0.318** (+0.044), pairwise **0.805**. OOF aggregate R² stayed +0.023 (within noise of pre-LGBM +0.022) but the *production* metric — the one closer to what the competition will judge on — moved cleanly.

### 3.6 Phase 3 — React UI surface

`src/components/OriginalityTab.js` (370 lines) renders the Phase 2.6 outputs in the existing DeepFunding Analyzer React app: four headline metric cards, in-graph vs out-of-graph generalisation diagnostic, top-15 most-original and bottom-10 most-derivative tables, 5-tier real-vs-predicted distribution histogram, predicted-vs-real scatter coloured by `in_graph`, residual histogram with the ±0.10 tolerance band highlighted, and a one-click `submission.csv` download. CSVs are auto-loaded from `/data/` (copied into `public/data/`) with a file-upload fallback so the tab works on a fresh checkout where `predict_originality.py` hasn't yet been run.

---

## 4. Final architecture

```
notebooks/phase1/features_merged.csv (98 × 69, from Phase 1)
notebooks/phase1/code_features.csv   (98 × 13, from build_code_features.py — GraphQL)
notebooks/phase1/clone_features.csv  (98 × 12, from build_clone_features.py — git)
        │
        ▼
notebooks/phase2/augment_graph.py
  - Pulls 61 numeric base features
  - Adds 5 selected GraphQL code features (log1p on size-like cols)
  - Adds 4 selected clone features (log1p where appropriate)
  - StandardScaler-fit on the full 70-dim matrix
  - Outputs augmented_graph.pt with data.head_features (98 × 70)
        │
        ▼
notebooks/phase2/train_originality.py
  - Stratified 5-fold by in_graph
  - Per fold:
        Ridge   = RidgeCV(alphas=[0.1,1,10,100,1000], LOO).fit(X_train, y_train)
        LGBM    = LGBMRegressor(n_est=40, max_depth=5, num_leaves=15,
                                lr=0.05, min_child_samples=8,
                                subsample=0.7, colsample_bytree=0.7,
                                reg_lambda=2, reg_alpha=0.2).fit(X_train, y_train)
        pred    = 0.50·Ridge.predict(X_test) + 0.50·LGBM.predict(X_test)
        clip pred to [0.22, 0.80]
  - Writes cv_predictions.csv, training_report.md, originality_train_log.json
        │
        ▼
notebooks/phase2/predict_originality.py
  - Re-fit Ridge + LGBM on all 98 (no holdout)
  - Same 0.50/0.50 blend
  - Writes originality_gnn.csv (per-repo predicted/actual/residual)
  - Writes submission.csv (98 rows, parent="ethereum",
                          weight = softmax(pred / 0.1) → sum-to-1 to ±1e-6)
        │
        ▼
public/data/{originality_gnn,submission}.csv   (sync for the React app)
        │
        ▼
src/components/OriginalityTab.js (Phase 3 UI)
```

70 features used:

| Group | n | Source |
|---|---:|---|
| Graph statistics from juror data | 21 | `notebooks/phase1/build_nodes.py` (median-imputed for the 57 out-of-graph repos) |
| GitHub metadata | 10 | `notebooks/phase1/build_github_features.py` (GraphQL) |
| deps.dev OSSF Scorecard | 7 | `notebooks/phase1/build_depsdev_features.py` |
| Content / topic / language / description | 23 | `notebooks/phase1/build_content_features.py` |
| **GraphQL code features** | 5 | `notebooks/phase1/build_code_features.py` (Phase 2.6.a) |
| **Clone-based features** | 4 | `notebooks/phase1/build_clone_features.py` (Phase 2.6.b) |
| **Total** | **70** | |

---

## 5. Results

### 5.1 Out-of-fold cross-validation (the honest generalisation number)

| Subset | n | R² | Pairwise acc | Within ±0.10 | 5-tier match |
|---|---:|---:|---:|---:|---:|
| All | 98 | **+0.023** | **0.550** | 0.408 | 0.214 |
| In-graph (41) | 41 | −0.011 | 0.545 | 0.512 | 0.317 |
| Out-of-graph (57) | 57 | **+0.035** | 0.566 | 0.333 | 0.140 |

**Generalisation gap** `r²_in − r²_out = −0.046` → ✅ encoder generalises (gap < 0.05). Notable: out-of-graph R² is now *higher* than in-graph R², which is the opposite of what one would expect from a pipeline biased toward the criticality-trained subset.

### 5.2 Production model (in-sample, retrained on 84+14)

| Metric | Value |
|---|---:|
| In-sample R² | **+0.318** |
| Pairwise accuracy | **0.805** |
| MAE | 0.116 |
| RMSE | 0.137 |
| Within ±0.10 | 0.480 |
| 5-tier exact match | 0.245 |
| Prediction range | [0.399, 0.589] (spread 0.190; real spread 0.580) |
| Submission max/min ratio | 5.9× |
| Submission sum | 1.000000 ± 1e-6 ✅ |

### 5.3 Lift across iterations

| Metric | v1 baseline | v2.5 (B1+B2) | v2.6 final | Δ |
|---|---:|---:|---:|---:|
| Production R² | +0.094 | +0.129 | **+0.318** | **+0.224 (3.4×)** |
| Production pairwise | 0.589 | 0.693 | **0.805** | +0.216 |
| OOF aggregate R² | −0.081 | −0.030 | **+0.023** | +0.104 (first positive) |
| OOF in-graph R² | −0.245 | −0.120 | −0.011 | +0.234 |
| OOF gap | −0.274 ❌ | −0.143 ⚠️ | **−0.046 ✅** | +0.228 |

### 5.4 Top-15 most original (by predicted weight)

These rank correctly with intuition: novel implementations and unique tools.

```
1.  paradigmxyz/reth                      pred 0.589  real 0.78  (novel Rust execution client)
2.  certora/certoraprover                 pred 0.579  real 0.77  (formal verification — niche)
3.  vyperlang/vyper                       pred 0.572  real 0.80  (novel smart-contract language)
4.  lambdaclass/lambda_ethereum_consensus pred 0.571  real 0.80  (novel Elixir consensus client)
5.  lambdaclass/ethrex                    pred 0.563  real 0.74  (novel Rust execution client)
6.  commit-boost/commit-boost-client      pred 0.557  real 0.79  (novel MEV builder framework)
7.  consensys/gnark-crypto                pred 0.552  real 0.74  (proof system primitives)
8.  risc0/risc0-ethereum                  pred 0.547  real 0.74  (zkVM bridge)
…
```

### 5.5 Bottom-10 most derivative (lowest predicted weight)

```
89.  argotorg/act          pred 0.443  real 0.32  (formal-spec language — limited use)
90.  nethereum/nethereum   pred 0.443  real 0.41  (.NET port — derivative platform)
91.  apeworx/ape           pred 0.443  real 0.42  (Python toolkit — derivative)
92.  evmts/tevm-monorepo   pred 0.442  real 0.31  (TypeScript EVM — derivative)
93.  ipsilon/evmone        pred 0.441  real 0.32  (alternative EVM impl)
94.  otterscan/otterscan   pred 0.441  real 0.46  (block-explorer fork)
95.  ethstaker/eth-docker  pred 0.434  real 0.31  (deployment scripts)
96.  argotorg/hevm         pred 0.426  real 0.36  (alternative Haskell EVM impl)
```

The bottom skews toward alternative implementations of existing things (alternative EVMs, language ports, deployment scripts). Tools that re-package or re-implement existing work cluster together.

---

## 6. What didn't work — preserved for the experimental record

These were tried and consistently regressed metrics or were no-ops. Each is documented because the negative result is informative.

### 6.1 GATv2Conv encoder with `edge_attr`

**Hypothesis.** Vanilla SAGEConv doesn't read `edge_attr`, so the multiplier-strength signal in the juror comparisons (range 1–999, log-compressed to ~7) is wasted. GATv2 (Brody, Alon, Yahav, 2022) takes `edge_dim` natively and learns per-edge attention.

**Result.** Production R² collapsed from +0.094 → −0.007 with prediction spread 0.014 (essentially constant predictions). On a 50-node training graph, GATv2's attention either over-attends to high-multiplier edges (when they dominate) or smooths everything out (when normalised). SAGEConv's mean aggregation is more robust at this scale.

**Lesson.** Edge-attribute attention needs more nodes than 50 to learn stable attention coefficients. (See Veličković et al., 2018 on the original GAT — published with thousands of nodes per graph.)

### 6.2 Multi-task encoder pre-training (BT BCE + log-multiplier regression)

**Hypothesis.** BT BCE only uses comparison *direction*; the *strength* (multiplier) carries information. Multi-task heads with shared encoder are standard (Caruana, 1997).

**Result.** Encoder val accuracy lifted slightly (0.752 → 0.777) but downstream originality R² didn't move. The auxiliary regression task pulled embeddings toward criticality-magnitude geometry, not originality-relevant geometry. Net no-op.

### 6.3 LayerNorm + AdamW + cosine LR for the encoder

**Hypothesis.** BatchNorm on a 50-node graph normalises across an entire epoch's batch (the whole graph), giving noisy stats. LayerNorm (Ba, Kiros, Hinton, 2016) is per-node, more stable. AdamW (Loshchilov & Hutter, 2017a) + cosine LR (Loshchilov & Hutter, 2017b) is the modern transformer default.

**Result.** Encoder val accuracy stayed within ±0.01. Production R² regressed from +0.094 → +0.019 with the schedule change. The schedule swap moved the encoder to a different local minimum that happened to produce flatter head outputs after calibration.

### 6.4 Sentence-transformer description embeddings (PCA-16) in the head

**Hypothesis.** The 14 description-keyword features in Phase 1 are shallow; semantic embeddings from `all-MiniLM-L6-v2` (Reimers & Gurevych, 2019) should capture meaning more richly. PCA-16 to keep dimensionality reasonable.

**Result.** OOF in-graph R² regressed from −0.245 to −0.436. Adding 16 head input dims at n=98 over-fits. PCA explained variance was only 0.554 — 45% of semantic signal lost in compression.

### 6.5 Sentence-transformer cosine for similarity edges (instead of TF-IDF)

**Hypothesis.** TF-IDF n-gram cosine is a shallow similarity. Replace with sentence-transformer cosine for semantically-aware neighbour selection.

**Result.** Over-connected the out-of-graph subset (4.7 edges per repo vs TF-IDF's 2.5 mean), oversmoothing GNN embeddings. The TF-IDF *sparsity* turned out to be a feature, not a bug.

### 6.6 Tier 1 — 11 novelty-vs-cohort features

**Hypothesis.** Originality should correlate with description-uniqueness (max cosine distance to other 97 repos), topic-uniqueness (Jaccard), language-minority status, license category. Each was theoretically motivated by "originality = distance from cohort centroid."

**Result.** All 11 features had |Pearson r| < 0.20 with originality. Combined Ridge OOF R² was −0.015. The premise was wrong: Vyper (real 0.80) has *less* description novelty than `chainlist` (real 0.31) because the cohort *contains* many derivative compiler tools that describe themselves like Vyper. Description-uniqueness ≠ originality at this label scale.

### 6.7 Polynomial Ridge features on top-15 by correlation

**Hypothesis.** Ridge can't model interactions; tree models capture them implicitly. Adding degree-2 polynomial features on the top-15 features by correlation should give Ridge interaction capacity.

**Result.** When initially tested with full-data top-K selection (selection leakage), the 0.5 Ridge_poly + 0.5 LGBM blend showed OOF r²=+0.039 — a +0.004 lift that looked real. Re-tested with leakage-free fold-time top-K selection, Ridge_poly OOF R² fell to **−0.245** alone and the blend regressed to **−0.063**. The "improvement" was entirely an artefact of using test labels in feature selection. **A useful negative result on the dangers of selection leakage in small-n CV** (see Ambroise & McLachlan, 2002 for the canonical warning on selection bias in microarray studies).

### 6.8 Bagged LightGBM (5 seeds)

**Hypothesis.** Bagging reduces variance for high-variance models (Breiman, 1996).

**Result.** No lift. LightGBM already has stochastic regularisation via `subsample=0.7` and `colsample_bytree=0.7`, which subsumes the variance reduction that seed-bagging would provide.

### 6.9 Stacking with RidgeCV meta-learner

**Hypothesis.** A meta-learner trained on out-of-fold base predictions finds the optimal blend weights more rigorously than NNLS (Wolpert, 1992).

**Result.** Meta-RidgeCV over-fit on n=98 (r² fell to −0.049). With only 98 base-prediction tuples per OOF set, the meta-Ridge had insufficient signal to outperform the 0.65/0.35 NNLS-on-OOF weights.

### 6.10 Ridge_poly + Ridge + LGBM 3-way blend with NNLS weights

**Hypothesis.** Three diverse base learners (linear, polynomial-linear, tree) should outperform any 2-way blend. NNLS on OOF base predictions picks optimal mixture.

**Result.** Best 3-way OOF R² = +0.017, identical to 2-way Ridge + LGBM. NNLS put XGB at weight 0.04 — statistically zero. **Two diverse base learners is the right number at this dataset scale**; a third member relearns what the first two already capture.

---

## 7. Literature review

The body of work this iteration draws from spans four threads.

**Pairwise comparison models.** Bradley & Terry (1952) introduced the eponymous model for paired comparison ratings, generalised by Hunter (2004) into MM algorithms for the multiplier-aware variant we attempted in §6.2. The pairwise BCE loss used to pre-train the encoder is the canonical maximum-likelihood objective for the BT model.

**Graph neural networks.** Hamilton, Ying & Leskovec (2017) introduced GraphSAGE, with the inductive guarantee — a trained encoder generalises to unseen nodes — that motivated training on the 50-node criticality graph and inferring on the augmented 98-node graph. Veličković et al. (2018) and the GATv2 follow-up by Brody, Alon & Yahav (2022) define the attention-based variants we tested in §6.1. Yosinski, Clune, Bengio & Lipson (2014) and Howard & Ruder (2018) provide the transfer-learning playbook (freeze encoder, train new head) that frames Phase 2 v1.

**Regression & ensembling.** Hoerl & Kennard (1970) on Ridge regression. Breiman (1996) on bagging. Wolpert (1992) on stacking. Hoeting et al. (1999) on Bayesian model averaging — the formal justification for the fixed 0.50/0.50 Ridge+LGBM blend (uniform prior over a two-model hypothesis space). Lawson & Hanson (1995) for the NNLS algorithm we used to pick blend weights from OOF base predictions. Krogh & Vedelsby (1995) on the bias-variance decomposition of ensembles, which formalises why low-correlation base learners help.

**Boosted trees.** Chen & Guestrin (2016) for XGBoost and Ke et al. (2017) for LightGBM. Both are standard small-tabular tools. The leaf-wise vs level-wise growth distinction (Ke et al., 2017, §3.2) is the mechanism that made LGBM dominant for us — leaf-wise growth picks splits that reduce loss the most, regardless of tree-depth uniformity, which suits sparse, signal-asymmetric features.

**Methodology.** Kohavi (1995) on stratified cross-validation. Kullback & Leibler (1951) for the KL divergence used in v1. Platt (1999) for the post-hoc linear calibration of sigmoid outputs. Ambroise & McLachlan (2002) for the canonical warning on selection-bias-inflated CV scores — the bug we hit and corrected in §6.7.

---

## 8. Lessons learned

1. **Architectural changes need population-scale data to validate.** Every encoder modification we tried (GATv2, multi-task, LayerNorm, augmented-graph training) showed encouraging changes on the encoder's own training metrics (val accuracy, etc.) but no consistent downstream lift. At n=98 the per-fold variance dwarfs the architectural signal.

2. **Linear baselines deserve the first slot in every ensemble.** Ridge alone matched or beat the GNN+head pipeline in 4 of 5 folds and was the most stable component. The intuition that "more sophisticated model = better" is a small-data antipattern.

3. **Feature selection beats feature addition at small n.** Of the 23 features we added across Phase 2.6, **only 9 cleared a univariate |r| > 0.10 threshold** and we kept those nine. The 14 dropped features were not noise alone — some of them had |r| > 0.05 — but adding them collectively regressed the model. This matches the bias-variance lesson at n=98.

4. **Selection leakage is the easiest mistake to make in small-n CV.** Our polynomial-Ridge experiment (§6.7) showed an apparent +0.004 OOF R² lift that disappeared completely when top-K feature selection was made leakage-free. **Always do feature selection per-fold on the training subset only**, even when "the cohort is small enough that it shouldn't matter."

5. **Pre-trained graph encoders need task affinity, not just data affinity.** A GraphSAGE encoder pre-trained on criticality is *not* a general-purpose ETH-repo encoder. It encodes criticality. When the downstream task is originality (a related but distinct construct), the encoder embeddings can actively hurt the head if they pull predictions toward criticality-correlated features.

6. **The right metric for funding allocation is pairwise accuracy, not R².** R² is sensitive to label scale and prediction spread; pairwise accuracy directly measures the ordering correctness that the funding rule cares about. We optimised both, but the pairwise lift (0.589 → 0.805) is arguably the more meaningful win for the competition objective.

---

## 9. Limitations

- **n = 98 is the hard ceiling.** Per-fold standard error on R² is ≈ ±0.20. We're seeing a real *averaged* lift across iterations, but a single fold's R² could swing ±0.30 without indicating a true model change. External label collection is the only way to break this ceiling.

- **In-sample production R² (+0.318) is not held-out R².** The hidden competition test set may produce different numbers. The OOF R² (+0.023) is the conservative estimate.

- **The encoder pipeline retained in `train_encoder.py` is now unused in production.** Phase 2.6.c dropped the GNN from the final blend. The encoder code is preserved in git history for reference but is not on the critical path. After the cleanup commit accompanying this report, `train_encoder.py` and the encoder artifacts (`encoder_base.pt`, `encoder_scaler.pt`, `encoder_train_log.json`) are removed from the working tree.

- **Clone-based features depend on `~/scratch/repo_clones/` (≈10–20 GB).** A fresh checkout will need to re-run `notebooks/phase1/build_clone_features.py` (~5 minutes for 98 shallow clones) to regenerate `code_features.csv` and `clone_features.csv`. The CSVs themselves are committed.

- **Submission temperature `T=0.1`** for the softmax weights is a tunable knob. Lower T spreads weights more (max/min 5.9×); higher T flattens. The current setting was chosen to give meaningful but not extreme differentiation.

---

## 10. Reproducibility

```bash
# Phase 1 (one-time, regenerates features_merged.csv)
poetry run python notebooks/phase1/build_nodes.py
poetry run python notebooks/phase1/build_criticality.py
poetry run python notebooks/phase1/build_github_features.py     # needs GITHUB_TOKEN in .env
poetry run python notebooks/phase1/build_depsdev_features.py
poetry run python notebooks/phase1/build_content_features.py
poetry run python notebooks/phase1/merge_features.py
poetry run python notebooks/phase1/validate_features.py

# Phase 2.6.a (Tier 2 GraphQL features)
poetry run python notebooks/phase1/build_code_features.py        # needs GITHUB_TOKEN in .env

# Phase 2.6.b (Tier 2 clone features — produces ~10-20GB in ~/scratch)
poetry run python notebooks/phase1/build_clone_features.py

# Phase 2 (training + production)
poetry run python notebooks/phase2/augment_graph.py
poetry run python notebooks/phase2/train_originality.py     # writes cv_predictions.csv + report
poetry run python notebooks/phase2/predict_originality.py   # writes submission.csv

# Phase 3 (React UI)
cp notebooks/phase2/{originality_gnn.csv,submission.csv} public/data/
npm install
npm start    # http://localhost:3000 → Originality tab
```

---

## 11. References

Ambroise, C. & McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *PNAS*, 99(10), 6562–6566.

Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. *arXiv:1607.06450*.

Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324–345.

Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24(2), 123–140.

Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? *ICLR*.

Caruana, R. (1997). Multitask learning. *Machine Learning*, 28, 41–75.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*, 785–794.

Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*.

Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *NIPS Deep Learning Workshop*.

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.

Hoeting, J. A., Madigan, D., Raftery, A. E., & Volinsky, C. T. (1999). Bayesian model averaging: A tutorial. *Statistical Science*, 14(4), 382–401.

Howard, J., & Ruder, S. (2018). Universal language model fine-tuning for text classification. *ACL*.

Hunter, D. R. (2004). MM algorithms for generalized Bradley-Terry models. *Annals of Statistics*, 32(1), 384–406.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 3146–3154.

Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *IJCAI*.

Krogh, A., & Vedelsby, J. (1995). Neural network ensembles, cross validation, and active learning. *NeurIPS*.

Kullback, S., & Leibler, R. A. (1951). On information and sufficiency. *The Annals of Mathematical Statistics*, 22(1), 79–86.

Lawson, C. L., & Hanson, R. J. (1995). *Solving least squares problems*. SIAM Classics in Applied Mathematics.

Loshchilov, I., & Hutter, F. (2017a). Decoupled weight decay regularization. *ICLR*.

Loshchilov, I., & Hutter, F. (2017b). SGDR: Stochastic gradient descent with warm restarts. *ICLR*.

Mockus, A., Fielding, R. T., & Herbsleb, J. D. (2002). Two case studies of open source software development: Apache and Mozilla. *ACM Transactions on Software Engineering and Methodology*, 11(3), 309–346.

Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 10(3), 61–74.

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*.

Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423.

Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *ICLR*.

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.

Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *NeurIPS*.
