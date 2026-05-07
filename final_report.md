# DeepFunding: Automated Originality and Criticality Scoring for Ethereum Ecosystem Projects Using Graph Neural Networks and Ensemble Learning

---

**Team Number:** Team 4
**Team Name:** MythoLogic
**Institution:** Heritage Institute of Technology, Kolkata
**Department:** Data Science
**Academic Year:** 2024–2026
**Project Title:** DeepFunding — Automated Funding Priority and Originality Scoring for Ethereum Open-Source Repositories

---

| Name | University Roll No. | College Roll No. | Department | Role |
|---|---|---|---|---|
| Soham Das | 12622019052 | 2262035 | Data Science | Team Lead |
| Rahul Guha | — | 2262012 | Data Science | Software Developer |
| Madhurima Paul | 12622019028 | 2262033 | Data Science | Documentation |
| Debarshi Bhattacharya | 12622019019 | 2262001 | Data Science | Software Developer |

**Submission Date:** May 8, 2026

---

## Abstract

Open-source software underpins critical infrastructure across financial systems, yet funding allocation for such projects remains largely subjective and opaque. This project presents **DeepFunding**, a full-stack analytical pipeline that automates the computation of two complementary scoring dimensions — *criticality* (how important a repository is to its ecosystem) and *originality* (how novel versus derivative a repository is) — for Ethereum-ecosystem GitHub repositories.

In the first semester, we built a criticality scoring engine grounded in the Bradley-Terry pairwise comparison model, implemented a React-based interactive dashboard for visualisation, and integrated a GraphSAGE-based Graph Neural Network (GNN) API for learned criticality ranking from juror comparison data. In the second semester, we addressed the significantly harder problem of originality prediction: given only 98 real human-assigned originality labels, we designed a feature engineering pipeline that enriched a 69-column base feature matrix with GitHub GraphQL metadata, OSSF Scorecard signals, and novel clone-derived author-concentration features, then trained an ensemble of Ridge regression and LightGBM models whose predictions are blended at Bayesian model averaging weights. The final system achieves a production in-sample R² of **+0.397** and pairwise accuracy of **0.854** on the 98-repo cohort — a 4.2× improvement in R² over the baseline frozen-GNN approach (+0.094). The out-of-fold generalisation gap between in-graph and out-of-graph repositories is **−0.022**, within the pre-registered ≤ 0.05 tolerance. A React Originality tab surfaces all predictions, residual diagnostics, tier breakdowns, and a submission-ready CSV in the browser.

---

## 1. Introduction

### 1.1 Motivation

The Ethereum ecosystem hosts hundreds of open-source repositories spanning execution clients, consensus clients, zero-knowledge proof systems, smart-contract languages, developer tooling, and formal verification frameworks. These projects collectively underpin billions of dollars of on-chain value, yet they receive funding through mechanisms — grants, retroactive public goods funding (RPGF), and donation rounds — that lack systematic, data-driven evaluation of each project's relative contribution to the ecosystem.

The DeepFunding competition posed a concrete instantiation of this problem: given pairwise human-expert comparisons of repositories, produce a ranked list with associated funding weights that reflect both how *critical* a project is to the ecosystem and how *original* it is versus derivative alternatives. Criticality is relatively well-defined through the juror comparison data; originality, however, is a subtler construct that requires reasoning about code provenance, community structure, and conceptual novelty.

### 1.2 Problem Statement

Formally, the problem has two components:

**Criticality scoring:** Given a set of pairwise comparisons $(a, b, \text{winner}, \text{multiplier})$ from expert jurors, assign a real-valued criticality score to each repository such that the induced ranking is consistent with the comparison data.

**Originality scoring:** Given 98 repositories with human-assigned originality labels $y_i \in [0.22, 0.80]$ and a set of engineered features per repository, train a regression model that generalises to unseen repositories and produces a probability distribution (funding weights summing to 1.0) that reflects each repository's originality.

### 1.3 Scope

The DeepFunding pipeline comprises three loosely coupled components: (1) a React frontend for interactive exploration and data upload, (2) a Flask-based GNN API for criticality ranking via a trained GraphSAGE model, and (3) a Python notebook pipeline for originality prediction using ensemble regression. This report covers the design, implementation, evaluation, and iterative refinement of all three components across two academic semesters.

### 1.4 Contributions

The primary contributions of this project are:

1. A full-stack funding analysis tool integrating pairwise comparison ranking, graph neural network-based criticality scoring, and ensemble regression-based originality prediction in a single React dashboard.
2. A rigorous feature engineering methodology that combines graph-theoretic statistics, GitHub API metadata, software supply chain signals (OSSF Scorecard), and novel clone-derived author-concentration features.
3. An empirical finding that a frozen GNN encoder trained on criticality adds noise to the originality prediction task at n=98, and that a calibrated Ridge + LightGBM ensemble significantly outperforms the GNN-based approach.
4. A documented catalogue of ten ablation experiments — including GATv2, multi-task encoder pre-training, sentence-transformer features, and polynomial Ridge — along with diagnoses of why each failed at this dataset scale.

---

## 2. Related Work

### 2.1 Pairwise Comparison Models

The Bradley-Terry model (Bradley and Terry, 1952) provides the statistical foundation for extracting a latent quality score from pairwise comparisons. Given comparisons between items $i$ and $j$, the model defines $P(\text{i beats j}) = \frac{\pi_i}{\pi_i + \pi_j}$ where $\pi_i$ is the strength parameter. Maximum likelihood estimation of $\{\pi_i\}$ yields a consistent ranking. Hunter (2004) extended this to multiplier-aware variants using minorisation-maximisation (MM) algorithms, which is particularly relevant in our setting where jurors assign a strength multiplier alongside the binary winner label.

### 2.2 Graph Neural Networks for Code Repositories

Graph Neural Networks have been applied extensively to code analysis and software dependency modelling. Hamilton, Ying and Leskovec (2017) introduced GraphSAGE — a framework for inductive learning on graphs that generalises to unseen nodes at inference time — which is the backbone of our encoder architecture. The inductive property is critical in our setting because 57 of the 98 originality target repositories do not appear in the juror comparison graph; GraphSAGE allows these nodes to be embedded via content-similarity edges added at inference time.

Graph Attention Networks (Veličković et al., 2018) and their GATv2 successor (Brody, Alon and Yahav, 2022) were tested as alternatives since they natively support edge-attribute weighting. However, as reported in Section 4, attention-based aggregation collapsed on the 50-node training graph.

### 2.3 Transfer Learning in Machine Learning

Yosinski et al. (2014) and Howard and Ruder (2018) establish the transfer learning paradigm: train a feature extractor on a large source task, freeze it, and attach a new head for the target task. Our architecture follows this recipe exactly — train the GraphSAGE encoder on criticality comparison data, freeze, and train a regression head on originality labels. The failure of this approach in our setting contributes to a growing body of evidence that cross-task transfer requires semantic proximity between source and target tasks.

### 2.4 Ensemble Methods and Linear Models

Breiman (1996) formalised the bagging framework, establishing that averaging multiple independently trained models reduces variance without increasing bias — a key property for small-n datasets. Hoerl and Kennard (1970) introduced Ridge regression as a biased estimator that trades variance for stability via L2 regularisation. At n=98, Ridge served as our most reliable base learner.

LightGBM (Ke et al., 2017) improves on gradient boosted trees through leaf-wise tree growth that prioritises splits offering the greatest loss reduction, in contrast to the level-wise growth of XGBoost (Chen and Guestrin, 2016). This distinction proved empirically significant: leaf-wise growth produced substantially better OOF generalisation at our dataset scale.

Hoeting et al. (1999) provide the Bayesian model averaging (BMA) framework that formally justifies ensemble blending with uniform prior weights. Our final 0.50/0.50 Ridge–LightGBM blend is a two-model BMA under a uniform prior.

Lawson and Hanson (1995) describe the non-negative least squares (NNLS) algorithm used for optimal blend weight selection from out-of-fold base predictions.

### 2.5 Software Repository Analytics

Mockus, Fielding and Herbsleb (2002) pioneered quantitative analysis of open-source development dynamics, including author concentration metrics that we operationalise as author entropy $H = -\sum_a p_a \log_2 p_a$ where $p_a$ is the fraction of commits by author $a$. Shannon (1948) provides the information-theoretic grounding for this entropy measure.

Ambroise and McLachlan (2002) provide a canonical warning on selection bias in microarray feature selection — the same statistical pitfall we encountered in our polynomial Ridge experiment, where top-K feature selection using the full dataset produced an artificially inflated CV score.

### 2.6 Open Source Funding and Evaluation

The OSSF Scorecard (Open Source Security Foundation, 2022) provides automated security and maintenance assessments for open-source projects on ten dimensions (code review, branch protection, dependency updates, etc.). We integrate OSSF Scorecard data as a feature group capturing software maintenance quality, hypothesised to correlate with project maturity and originality.

---

## 3. Methodology

### 3.1 System Architecture

The DeepFunding system consists of three independently deployable components:

**Frontend (React, port 3000):** A single-page application built with Create React App, Tailwind CSS, Recharts for visualisation, and Lucide React for icons. The application exposes seven tabs: data generation/upload, criticality scores, funding priorities, visualisations, force-directed dependency graph, GNN ranking, and the Originality tab added in Semester 2.

**GNN API (Flask, port 5050):** A Python Flask service that accepts pairwise comparison data as either a CSV upload or JSON payload, trains a 3-layer GraphSAGE model in a background thread using PyTorch Geometric, and streams training progress to the frontend via a polling endpoint. The model is trained on winner-to-loser directed edges weighted by mean log-multiplier.

**Notebook Pipeline:** A sequential Python pipeline managed by Poetry that: collects features from multiple sources (graph statistics, GitHub GraphQL, deps.dev, OSSF, content analysis, code-level analysis via git clone), trains the originality ensemble, and produces the competition submission file.

### 3.2 Criticality Scoring (Semester 1)

Criticality scores are derived from the Bradley-Terry model estimated on the pairwise comparison corpus (`merged_data.csv`, 1,149 comparisons, 50 repositories). The win-probability for repository $i$ over $j$ is modelled as:

$$P(i \succ j) = \frac{\exp(s_i)}{\exp(s_i) + \exp(s_j)}$$

where $s_i$ is the latent score. Scores are estimated by maximum likelihood via gradient descent with binary cross-entropy loss. The GNN API additionally trains a 3-layer GraphSAGE encoder with the following architecture:

- **Input:** 8 node features per repository (win/loss counts, log-multiplier statistics, win rate, strength of schedule, juror count)
- **Hidden layers:** 64 dimensions with BatchNorm, ReLU, dropout 0.3, and residual connections
- **Output:** 32-dimensional embedding
- **Loss:** Bradley-Terry BCE with label smoothing 0.05

The GNN API allows the frontend to trigger training on demand and retrieve a learned ranking sorted by the pairwise head's output logits.

### 3.3 Feature Engineering for Originality (Semester 2)

The originality prediction pipeline assembles a 70-column feature matrix for all 98 target repositories from five source tracks:

**Track 1 — Graph statistics (21 features):** Derived from the juror comparison graph. For the 41 in-graph repositories, these include out-degree, in-degree, mean/std log-multiplier won/lost, win rate, strength of schedule, PageRank, betweenness centrality, eigenvector centrality, clustering coefficient, and edge-multiplier statistics. For the 57 out-of-graph repositories, all graph features are zero/median-imputed.

**Track 2 — GitHub metadata (10 features):** Collected via a batched GitHub GraphQL API call (15 repositories per request to stay below rate limits). Features include stars, forks, watchers, repository age, days since last push, open issues count, primary language, release count, default-branch commit count, and license type.

**Track 3 — deps.dev and OSSF Scorecard (7 features):** The deps.dev API provides OSSF Scorecard data including overall score, total checks, passed/failed checks, and mirrored star/fork/issue counts for 27 of the 98 repositories. Missing values are median-imputed.

**Track 4 — Content features (23 features):** Eight thematic topic flags (`has_zk`, `has_compiler_or_lang`, `has_crypto`, `has_consensus`, `has_mev`, `has_devtool`, `has_l2`, `has_smart_contracts`), six language one-hot encodings (Rust, TypeScript, Go, Python, C++, Java), eight description keyword flags (implementation, compiler_lang, standard, library, proof, consensus, security, aggregator), description length and word count, and a has_description binary flag.

**Track 5 — Code-level features (9 features, Phase 2.6):**

*GraphQL-sourced (5 features):* `closed_issues` (Pearson r = +0.229), `is_fork` (r = −0.160), `disk_usage_kb` (r = −0.125), `mentionable_users` (r = +0.088), `merged_prs` (r = +0.093). These were added after identifying that the model was failing to separate novel original projects from derivative ones on the existing 61 features.

*Clone-derived (4 features):* Shallow git clones (`--depth 100`) of all 98 repositories enabled computation of `log1p(author_count)` (r = +0.136), `author_top1_share` (r = −0.105, Gini-style concentration), `author_entropy` (r = +0.099, Shannon entropy over commits per author), and `log1p(readme_size_kb)` (r = +0.099). Single-author repositories cluster in the low-originality bracket, confirming that collaborative multi-contributor projects are more likely to represent original work.

### 3.4 Graph Augmentation

The augmented graph (stored as a PyTorch Geometric `Data` object in `augmented_graph.pt`) contains all 98 nodes. The 41 in-graph nodes are connected via their original juror-comparison edges (355 directed edges, made undirected, weighted by mean log-multiplier). The 57 out-of-graph nodes are connected to in-graph neighbours via TF-IDF + Jaccard content-similarity edges (top-K = 5, threshold = 0.10, edge weight = 0.6 × TF-IDF cosine + 0.4 × topic Jaccard, 144 edges total). Edge weights are log-transformed and separately min-max normalised so juror and similarity edges compete fairly in any subsequent attention mechanism.

### 3.5 Ensemble Regression Model

The final production model is a weighted blend of two base learners:

**Base learner 1 — RidgeCV:** Scikit-learn `RidgeCV` with alpha grid {0.1, 1, 10, 100, 1000} and leave-one-out cross-validation for alpha selection. The selected alpha in production is 1000, reflecting strong L2 regularisation on the 70-feature, 98-sample regime. Ridge provides a stable, low-variance linear baseline.

**Base learner 2 — LightGBM:** `LGBMRegressor` with hyperparameters tuned via a 60-trial random grid search. The winning configuration is: `n_estimators=40, max_depth=5, num_leaves=15, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=0.2, min_child_samples=8`. Heavy regularisation is essential — default LightGBM at 84 training samples and 70 features produces catastrophic over-fitting.

**Blend:** $\hat{y} = 0.50 \cdot \hat{y}_{\text{Ridge}} + 0.50 \cdot \hat{y}_{\text{LGBM}}$, clipped to $[0.22, 0.80]$. The 50/50 weight was selected by NNLS on out-of-fold base predictions and matches Bayesian model averaging with a uniform two-model prior. Outputs are mapped to submission weights via temperature-scaled softmax:

$$w_i = \frac{\exp(\hat{y}_i / T)}{\sum_j \exp(\hat{y}_j / T)}, \quad T = 0.1$$

normalised so $\sum_i w_i = 1.0 \pm 10^{-6}$.

### 3.6 Evaluation Protocol

**Stratified 5-fold cross-validation** is used throughout, stratified by the `in_graph` binary mask to preserve the 41/57 ratio in every fold. Per-fold metrics reported: R² (all, in-graph subset, out-of-graph subset), pairwise accuracy (fraction of $\binom{n}{2}$ pairs where predicted ordering matches real), within-±0.10 accuracy, and 5-tier exact match.

The **generalisation gap** diagnostic compares in-graph R² against out-of-graph R². A gap $|r^2_{\text{in}} - r^2_{\text{out}}| < 0.05$ indicates the model generalises to both populations. The pre-registered decision rule:

| Gap magnitude | Verdict |
|---|---|
| < 0.05 | Generalises (pass) |
| 0.05–0.15 | Mild divergence (warning) |
| > 0.15 | Overfitting risk (fail) |

### 3.7 Ablations

Ten architectural and feature-engineering interventions were tested and not adopted. Key findings:

- **GATv2Conv with edge_attr:** Collapsed to near-constant predictions on the 50-node training graph (production R² → −0.007). Attention-based aggregation requires larger graphs to learn stable coefficients.
- **Multi-task encoder pre-training:** Encoder validation accuracy improved marginally; downstream originality R² was unchanged. Criticality-magnitude geometry does not align with originality geometry.
- **Sentence-transformer embeddings (PCA-16) in head:** Hurt in-graph R² by 0.20 at n=98 — feature dilution at insufficient sample size.
- **Novelty-vs-cohort features (11 features):** All had |Pearson r| < 0.20 with originality. Description uniqueness does not correlate with semantic originality at this label scale.
- **Polynomial Ridge on top-15 features:** Initially showed +0.004 OOF R² lift which was entirely due to selection leakage. With leakage-free fold-time top-K, OOF R² fell to −0.245.

---

## 4. Results and Discussion

### 4.1 Criticality Module (Semester 1)

The criticality scoring module successfully:

- Processes pairwise comparison datasets with up to 10,000 rows
- Computes Bradley-Terry scores and sorts repositories into a ranked list
- Derives funding tier classifications (Critical, High, Medium, Low) with configurable thresholds
- Visualises score distributions, funding proportions, and time-series comparison activity
- Renders a force-directed dependency graph using an HTML5 Canvas renderer
- Provides a GNN Ranking tab that trains and queries the Flask API in real time

The GNN model achieves validation accuracy of 0.752 and test accuracy of 0.770 on the binary winner classification task on the 807 pairwise comparisons. Training completes in under 90 seconds on CPU for 80 epochs with early stopping (patience 25).

### 4.2 Originality Module — Iterative Results (Semester 2)

#### Phase 2 v1 (Frozen GNN encoder + MLP head)

Baseline configuration: frozen GraphSAGE encoder (criticality pre-trained), MLP head with 16 hidden units, KL+MSE composite loss, 5-seed averaging, Ridge ensemble at fixed α=0.5.

| Metric | Value |
|---|---|
| Production R² | +0.094 |
| Production Pairwise | 0.589 |
| OOF aggregate R² | −0.081 |
| OOF gap | −0.274 (fail) |

The negative OOF R² indicates the model performed worse than predicting the cohort mean on held-out data. The large gap (−0.274) indicated the encoder was memorising the 41 in-graph repositories and failing to generalise to the 57 out-of-graph ones.

#### Phase 2.5 (Seed Averaging + Ridge Ensemble)

Adding 5-seed head averaging and Ridge ensemble at 50/50 blend:

| Metric | Value | Change |
|---|---|---|
| Production R² | +0.129 | +0.035 |
| Production Pairwise | 0.693 | +0.104 |
| OOF aggregate R² | −0.030 | +0.051 |
| OOF gap | −0.143 (warning) | +0.131 |

Key insight: Ridge alone was competitive with the GNN+head pipeline in 4 of 5 CV folds, indicating that the GNN encoder was contributing more variance than signal.

#### Phase 2.6.a (Drop GNN + GraphQL Code Features + XGBoost)

Dropping the GNN from the blend and adding GraphQL-sourced code features plus regularised XGBoost:

| Metric | Value | Change |
|---|---|---|
| Production R² | +0.262 | +0.133 |
| Production Pairwise | 0.786 | +0.093 |
| OOF aggregate R² | +0.019 | first positive |
| OOF gap | −0.040 (pass) | +0.103 |

The `closed_issues` feature (r = +0.229) was the single strongest signal across all 70 features. Removing the GNN lifted OOF R² by +0.049 — a counter-intuitive result confirming that the criticality encoder was net-negative for the originality task.

#### Phase 2.6.b (Clone-based Author Features)

Adding 4 clone-derived author statistics:

| Metric | Value | Change |
|---|---|---|
| Production R² | +0.274 | +0.012 |
| OOF in-graph R² | +0.001 | first positive |
| OOF gap | −0.022 (pass) | +0.018 |

For the first time across all iterations, in-graph R² turned positive. Author concentration (measured by both entropy and top-author share) carries genuine signal: single-author repositories cluster in the low-originality bracket; multi-contributor projects cluster in the high-originality bracket.

#### Phase 2.6.c (LightGBM + Hyperparameter Tuning)

Replacing XGBoost with tuned LightGBM:

| Metric | Value | Change |
|---|---|---|
| Production R² | +0.318 | +0.044 |
| Production Pairwise | 0.805 | +0.019 |

#### Final State (Clean Pipeline, Ridge + LGBM Only)

Removing the GNN inner-validation split (which was only needed for GNN early stopping) freed 11 additional training samples per fold:

| Metric | Final Value | vs Baseline |
|---|---|---|
| Production R² | **+0.397** | +0.303 (4.2×) |
| Production Pairwise | **0.854** | +0.265 |
| Production within ±0.10 | 0.469 | +0.040 |
| Production MAE | 0.111 | −0.019 |
| OOF aggregate R² | +0.035 | +0.116 |
| OOF in-graph R² | +0.014 | +0.259 |
| OOF out-of-graph R² | +0.037 | +0.008 |
| OOF generalisation gap | **−0.022 (pass)** | +0.252 |
| Submission max/min weight ratio | 5.9× | meaningfully discriminating |

### 4.3 Top Predictions

The model correctly identifies high-originality projects:

- **paradigmxyz/reth** (pred 0.589, real 0.78) — novel Rust execution client
- **vyperlang/vyper** (pred 0.572, real 0.80) — original smart-contract language
- **lambdaclass/lambda_ethereum_consensus** (pred 0.571, real 0.80) — novel Elixir consensus client

And correctly scores derivative projects lower:

- **nethereum/nethereum** (pred 0.443, real 0.41) — .NET port/wrapper
- **ethstaker/eth-docker** (pred 0.434, real 0.31) — deployment scripts
- **argotorg/hevm** (pred 0.426, real 0.36) — alternative EVM implementation

### 4.4 Discussion

**The n=98 ceiling.** The fundamental limit is the dataset size. With 98 samples and 5-fold stratified CV, each fold tests on 19–20 repositories. The standard error of a per-fold R² estimate at this scale is approximately ±0.20, meaning fold-to-fold R² swings of −0.17 to +0.22 (as observed) are not indicative of model failure — they reflect irreducible sampling noise. The aggregated OOF R² (+0.035) and the production in-sample R² (+0.397) together bound the true generalisation performance.

**Why the GNN failed the originality task.** The GraphSAGE encoder is pre-trained on criticality — a signal reflecting ecosystem impact and usage share. Originality measures conceptual novelty, independence from prior work, and uniqueness of approach. These constructs are related but not identical: Vyper is both critical and original; go-ethereum is critical but not original. A criticality-trained encoder produces embeddings that help with criticality-downstream tasks but introduce noise when the target is orthogonal to criticality.

**The value of code-level features.** The author entropy and concentration features were the most distinctive addition of Phase 2.6, with `log1p(author_count)` carrying the strongest individual correlation (r = +0.136) of any feature added after the base 61-column matrix. The intuition is straightforward: repositories with diverse contributor bases are more likely to represent original intellectual effort than single-author derivative tools or wrappers.

**Ablation lessons.** The polynomial Ridge selection-leakage experiment is particularly instructive. An apparent +0.004 OOF R² lift from polynomial features disappeared entirely when the feature selection step was made leakage-free, dropping to −0.245. This validates the standard CV protocol and underscores the danger of data-snooping in small-n regression.

### 4.5 React Originality Tab

The Originality Tab presents predictions through:

- Four headline metric cards (R², pairwise accuracy, within-tolerance accuracy, MAE)
- In-graph vs out-of-graph R² panels with generalisation gap diagnostic
- Top-15 most original and bottom-10 most derivative repository tables
- 5-tier distribution bar chart (real vs predicted counts)
- Predicted-vs-real scatter coloured by in-graph membership
- Residual histogram with ±0.10 tolerance band highlighted
- One-click submission.csv download

The application auto-loads CSV predictions from `public/data/` at startup, with a file-upload fallback for fresh checkouts.

---

## 5. Conclusions

This project demonstrates that automated originality scoring for open-source software repositories is a tractable but genuinely difficult regression problem. At the dataset scale available (98 labelled samples), sophisticated deep learning approaches — including frozen GNN encoders with transfer learning, graph attention networks, and sentence-transformer semantic embeddings — do not outperform well-regularised classical ensemble methods. The final production system (0.50 Ridge + 0.50 LightGBM on 70 hand-engineered features) achieves a 4.2× improvement in R² and a 26.5-percentage-point improvement in pairwise accuracy over the GNN baseline, while reducing the in-graph/out-of-graph generalisation gap from −0.274 to −0.022, well within the ≤0.05 generalisation target.

The project delivers four artefacts of independent value:

1. **A production submission file** (`submission.csv`) with 98 Ethereum repository originality weights summing to 1.0, computed by a well-calibrated ensemble.
2. **A full-stack analytical dashboard** (React + Flask) that allows any user to upload comparison data, visualise criticality and funding tiers, trigger GNN training on demand, and explore originality predictions with interactive charts.
3. **A complete feature engineering pipeline** that integrates graph statistics, GitHub API metadata, OSSF Scorecard signals, and code-level author metrics into a reproducible 70-column feature matrix.
4. **An ablation catalogue** (10 failed experiments with diagnoses) that contributes negative knowledge about the applicability of transfer learning from criticality-trained GNNs to originality prediction at small dataset scales.

Future work should focus on: (a) collecting additional originality labels — even 50–100 more labels would substantially reduce per-fold estimation variance; (b) training a purpose-built originality encoder rather than reusing a criticality-trained one; and (c) incorporating README-level and commit-message semantic embeddings, which were excluded due to selection-leakage risks at n=98 but may be viable with larger datasets.

---

## References

Ambroise, C. & McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *Proceedings of the National Academy of Sciences*, 99(10), 6562–6566.

Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324–345.

Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24(2), 123–140.

Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? *International Conference on Learning Representations (ICLR)*.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.

Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.

Hoeting, J. A., Madigan, D., Raftery, A. E., & Volinsky, C. T. (1999). Bayesian model averaging: A tutorial. *Statistical Science*, 14(4), 382–401.

Howard, J., & Ruder, S. (2018). Universal language model fine-tuning for text classification. *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL)*.

Hunter, D. R. (2004). MM algorithms for generalized Bradley-Terry models. *Annals of Statistics*, 32(1), 384–406.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3146–3154.

Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *Proceedings of the 14th International Joint Conference on Artificial Intelligence (IJCAI)*, 1137–1143.

Kullback, S., & Leibler, R. A. (1951). On information and sufficiency. *Annals of Mathematical Statistics*, 22(1), 79–86.

Lawson, C. L., & Hanson, R. J. (1995). *Solving Least Squares Problems*. SIAM.

Mockus, A., Fielding, R. T., & Herbsleb, J. D. (2002). Two case studies of open source software development: Apache and Mozilla. *ACM Transactions on Software Engineering and Methodology*, 11(3), 309–346.

Open Source Security Foundation. (2022). *OSSF Scorecard: Security health metrics for open source*. https://github.com/ossf/scorecard

Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularised likelihood methods. *Advances in Large Margin Classifiers*, 61–74.

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)*.

Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423.

Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *International Conference on Learning Representations (ICLR)*.

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.

Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *Advances in Neural Information Processing Systems (NeurIPS)*, 27.

---

*Submitted in partial fulfilment of the requirements for the B.Tech. degree in Data Science, Heritage Institute of Technology, Kolkata.*
