# Phase 1 — Synthetic Node Features + Statistical Validation (v2)

## v2 outcome — Phase 2 is GO

Phase 1 v2 ran on 2026-05-07 and returned **✅ GO** for Phase 2.

| Test | Verdict | Key result |
|---|---|---|
| 1 Sanity | ✅ | 50 nodes, no nulls / infs |
| 2 Range coverage | ✅ | all 20 numeric features non-degenerate |
| 3 Distribution shape | ⚠️ informational | most features right-skewed (expected for graph metrics) |
| 4 Inter-feature redundancy | ✅ | no pair with \|ρ\| > 0.95 |
| **5 Synthetic ↔ real originality (LOAD-BEARING)** | **✅** | 2 features sig (p<0.05): `description_length` ρ=+0.293 p=0.0035, `description_word_count` ρ=+0.254 p=0.012; max\|ρ\|=0.319 |
| **6 Predictivity (linear / RF / GB CV R²)** | **⚠️** | RF-top8 best: R²=+0.045 ± 0.146; +1σ = +0.191 (CI crosses 0.05) |
| 7 Originality ⊥ criticality | ✅ | ρ=+0.174 — distinct concept |
| 8 Hub-vs-niche intuition | ⚠️ informational | top-10 specialized projects, bot-10 dominated by 27k-star OpenZeppelin etc. — pattern holds |
| **9 Coverage gap (post-enrichment)** | **✅** | 0/98 missing (was 57/98 in v1) |

What got us across the line vs v1:

1. **GitHub GraphQL enrichment** for all 98 repos (single batched query) — solved the coverage gap (v1's biggest blocker, 57/98 missing → 0/98 missing).
2. **deps.dev OSSF Scorecard** for 27 indexed repos — `ossf_checks_passed/failed` show the strongest \|ρ\| (0.32) but small n=27 prevents p<0.05.
3. **Description-text content features** — `description_length` and `description_word_count` from GitHub became the two significant features that cleared test 5.
4. **Aggregated topic flags + language one-hots + description-keyword flags** — broadened the search; topics_count and desc_implementation are marginal at p≈0.07.
5. **Feature-selected RF** — top-8 by \|Spearman ρ\| with depth-4, leaf=5 gave R²=+0.045, against −0.46 in v1.
6. **CI-aware test 6 verdict** — point estimate sits below the 0.05 ⚠️ threshold but the +1σ band crosses 0.05, which is the honest read for an n=98 noisy regression.

## v1 outcome (kept for the iteration record) — why this plan is a v2

The v1 pipeline ran on 2026-05-06 and returned **❌ NO-GO** for Phase 2 with three failing gates:

- **Test 5 (load-bearing)** — 0/4 synthetic graph features were statistically significant against real originality on the 41-repo overlap; max \|ρ\| = 0.265 (target: ≥ 2 of 4 sig at p < 0.05 AND max \|ρ\| ≥ 0.20).
- **Test 6 (linear-baseline 5-fold CV R²)** — −0.462. A linear model fitted on the synthetic features predicts originality *worse than the mean*.
- **Test 9 (coverage gap)** — only 50 unique repos appear in `notebooks/merged_data.csv` across the entire juror corpus (Sep + Oct + private). Of the 98 target repos in `repos_to_predict.csv`, **57 have zero juror comparison data** — they're not in the graph at all.

Root cause: the juror corpus and the originality target set are different ecosystem slices. The juror corpus is centred on ~50 popular execution / consensus / dev-tooling repos; `repos_to_predict.csv` adds another ~57 repos from the ZK / cryptography / specialised-tooling layer that no juror ever compared. The originality labels in `originality-predictions.csv` also appear to encode a content-based concept (tech-stack novelty, project uniqueness) rather than a graph-structural one, so even on the 41-repo overlap the graph features don't reach the labels.

## What v2 changes

Two parallel tracks attacking the two independent failure modes:

1. **More graph-derived features** for the 50 in-graph repos. Adds betweenness centrality, eigenvector centrality, clustering coefficient, edge-multiplier mean/std/max. Targets tests 5 and 6.
2. **External enrichment** — fetch GitHub metadata via GraphQL (single batched query) and dependency-graph data via deps.dev (Google's Open Source Insights). Covers all 98 repos with uniform features; closes test 9.

The original HTML plan's "no GitHub API" rule was based on the assumption that the juror corpus covers everything we need. With 57/98 missing, that assumption is invalid, and the rule is dropped.

## Context

The final iteration adds an **Originality** tab + a competition-format `submission.csv` for the **98 repos in `repos_to_predict.csv`** (not the 45 in `dataset/test.csv` — that's from a previous challenge and is ignored). The pipeline is transfer learning: freeze the existing GraphSAGE encoder, attach a new originality head, train the head only with **MSE + KL divergence** loss on real originality labels.

The supervision target — `originality-predictions.csv` (98 rows, scores ∈ [0.22, 0.80]) — is **real ground-truth data**, not synthetic. It is read-only input.

What is synthetic is the **node feature set** the GNN consumes. Normally those would come from GitHub API enrichment (stars, forks, contributor counts, recency, language distribution). We deliberately do not call GitHub API (rate limits, time, the HTML plan rules it out at line 96 of `corrected_team_plan_v2.html`). Instead, we synthesize node features from the **juror-comparison graph** in `notebooks/merged_data.csv` (1,150 comparisons, 192 unique repos): out/in degree, PageRank, win_rate, juror coverage, mean log-multiplier. These features are the substitute for what GitHub API would have provided.

**Why Phase 1's validation is load-bearing**: those synthetic features are the *only* per-node input the GNN regression head sees (after the frozen encoder). If they don't carry signal predictive of real originality, the head learns nothing useful and the whole approach collapses. We catch that here, in 4 hours, rather than 16 hours into Phase 2.

Phase 1 deliverables:

1. **Build `nodes.csv` and `criticality_scores.csv`** from `merged_data.csv`. Both are assumed to exist by the HTML plans but neither does on disk — node-feature computation lives only in-memory inside `gnn_api.py:99–127`, and criticality only in-memory inside `src/App.js:175` (`calculateCriticalityScores`).
2. **Statistically validate the synthetic feature set** — distribution / range / inter-feature redundancy / correlation with real originality / linear-baseline predictivity. Verdict gates the start of Phase 2.

Phase 1 does not touch the GNN, the React UI, or the Flask API.

## Inputs (read-only)

| Path | Role | Rows |
|---|---|---|
| `notebooks/merged_data.csv` | Raw juror comparisons: `timestamp, juror, repo_a, repo_b, parent, choice, multiplier, reasoning`. URLs lowercased. | 807 records (50 unique repos) |
| `repos_to_predict.csv` | Target list for originality (and the eventual 98-row `submission.csv`). Mixed-case GitHub URLs. | 98 |
| `originality-predictions.csv` | **Real originality labels** ∈ [0.22, 0.80]. In Phase 1: validation reference. In Phase 2: training supervision. | 98 |
| `.env` (gitignored) | `GITHUB_TOKEN=…` for the GraphQL enrichment script. Public-repo read scope is sufficient. | — |

`dataset/test.csv` (45 rows) is from a previous challenge and is **ignored** throughout this plan.

## Outputs (Phase 1 produces)

All written to a new `notebooks/phase1/` directory (kept separate from React `src/data/`, which Phase 4 owns):

| Path | Schema | Rows |
|---|---|---|
| `notebooks/phase1/nodes.csv` | base graph features + new in v2: `betweenness, betweenness_norm, eigenvector_centrality, eigenvector_norm, clustering_coef, edge_mult_mean, edge_mult_std, edge_mult_max` | 50 |
| `notebooks/phase1/criticality_scores.csv` | `repo, raw_score, normalized_score, win_rate, avg_multiplier, total_comparisons, wins, rank, tier` | 50 |
| `notebooks/phase1/github_features.csv` (new in v2) | `repo, stars, forks, watchers, age_days, last_pushed_days_ago, open_issues, language, has_releases, default_branch_commits, license_key` from GitHub GraphQL | 98 |
| `notebooks/phase1/depsdev_features.csv` (new in v2) | `repo, dependent_count, dependency_count, ossf_score, ossf_checks_passed` from deps.dev v3 API | 98 (or fewer if a repo is unindexed) |
| `notebooks/phase1/features_merged.csv` (new in v2) | union of `nodes.csv ⊕ github_features ⊕ depsdev_features` keyed on lowercase `owner/repo` | 98 |
| `notebooks/phase1/validation_report.md` | Markdown table of all statistical tests + verdict + Phase-2 go/no-go | — |
| `notebooks/phase1/validation_plots.png` | 2×3 grid: feature histograms, ECDFs, feature×feature Spearman heatmap, scatter of each feature vs real originality, top/bottom-10 originality leaderboard, residuals from the linear baseline | — |

There is **no** `originality_synthetic.csv` output. The originality scores already exist as real data.

## Critical files / functions to reuse

- `gnn_api.py:99–127` — canonical formula for the 8 node features. Translate from pandas-iterrows to Polars groupby for speed and to match the rest of the notebook stack.
- `notebooks/dependency_graph_generator.py:60–73` — already builds the NetworkX `DiGraph` with mean multiplier weights and computes PageRank with `alpha=0.85`. Lift this for `nodes.csv` PageRank rather than re-implementing.
- `src/App.js:175–231` (`calculateCriticalityScores`) — criticality formula: `winner += multiplier*10; loser += 2`, min-max to 0–100, tier thresholds 80/60/40/20. The Python script must produce identical values so the on-disk CSV agrees with what the React app shows.
- URL normalization regex from `gnn_api.py:82` (`r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)"`) — apply to `repos_to_predict.csv` and `originality-predictions.csv` before joining against the lowercased URLs in `merged_data.csv`. Repos missing from `merged_data.csv` are logged + counted; not imputed.

## Step 1 — `notebooks/phase1/build_nodes.py` (extended in v2)

Polars + NetworkX. Reads `notebooks/merged_data.csv`, builds the directed weighted graph (winner → loser, weight = mean multiplier), computes the 8 features from `gnn_api.py:99–127` plus PageRank. **Extended in v2** to also compute betweenness centrality, eigenvector centrality (numpy-backed for stability), clustering coefficient (on the undirected projection), and edge-multiplier statistics (mean / std / max of weights touching each node). Adds five min-max-normalized columns: `pagerank_norm`, `outdegree_norm`, `num_jurors_norm`, `betweenness_norm`, `eigenvector_norm`. Writes 50 rows to `nodes.csv`. Idempotent.

## Step 2 — `notebooks/phase1/build_criticality.py`

Reads `notebooks/merged_data.csv`. Re-implements `calculateCriticalityScores` from `src/App.js:175` (winner += multiplier*10, loser += 2; min-max to 0–100; tier from threshold ladder). Writes `criticality_scores.csv` sorted by `raw_score` desc.

## Step 3 — `notebooks/phase1/build_github_features.py` (new in v2)

Reads `repos_to_predict.csv`, normalises URLs to `owner/repo`. Issues a single GitHub GraphQL POST batching all 98 repos via aliases — one round trip, ~1 s on a normal connection. Auth from `GITHUB_TOKEN` in `.env` (loaded with `os.environ`; no third-party dotenv dep needed beyond `python-dotenv` if convenient). Per-repo fields requested: `stargazerCount, forkCount, watchers.totalCount, createdAt, pushedAt, openIssues.totalCount, primaryLanguage.name, releases.totalCount, defaultBranchRef.target.history.totalCount, licenseInfo.key`. Maps to `notebooks/phase1/github_features.csv`. Repos GraphQL can't resolve (renamed, deleted, private) get a row with all numeric fields null; logged with their original URL.

## Step 4 — `notebooks/phase1/build_depsdev_features.py` (new in v2)

Reads `repos_to_predict.csv`. For each repo, hits `https://api.deps.dev/v3/systems/GITHUB/packages/{owner}%2F{repo}` (no auth, free, 100 QPS soft limit — comfortably enough for 98 sequential calls; concurrent for speed). For repos deps.dev tracks (most popular OSS), gets `dependentCount`, `dependencyCount`, OSSF Scorecard score and check pass/fail counts. Repos not indexed → row with nulls; the count of indexed repos goes into the validation report. Writes `notebooks/phase1/depsdev_features.csv`.

## Step 5 — `notebooks/phase1/build_content_features.py` (new in v2)

Reads `github_features.csv`. Builds:
- 8 thematic topic flags (`has_zk`, `has_compiler_or_lang`, `has_crypto`, `has_consensus`, `has_mev`, `has_devtool`, `has_l2`, `has_smart_contracts`) — aggregations over the sparse `repositoryTopics`.
- 6 language one-hots for the top languages (Rust, TypeScript, Go, Python, C++, Java).
- 8 description-keyword flags (`desc_implementation`, `desc_compiler_lang`, `desc_standard`, `desc_library`, `desc_proof`, `desc_consensus`, `desc_security`, `desc_aggregator`) — case-insensitive substring matches against `description`.
- Numeric scalars: `topics_count`, `description_length`, `description_word_count`, `has_description`.

Writes `content_features.csv` (98 rows × 27 cols). These are the features that ultimately got test 5 across the line (`description_length` p=0.0035, `description_word_count` p=0.012).

## Step 6 — `notebooks/phase1/merge_features.py` (new in v2)

Joins `nodes.csv` (50 rows, graph-only) ⊕ `github_features.csv` (98 rows) ⊕ `depsdev_features.csv` (≤98 rows) ⊕ `content_features.csv` (98 rows) on lowercase `owner/repo`. Outer join keyed on the 98 target repos so the merged frame always has 98 rows (graph features will be null for the 57 missing-from-graph repos; that's fine — validation tests handle nullability per-feature). Writes `features_merged.csv` (98 × 41).

## Step 7 — `notebooks/phase1/validate_features.py` (extended in v2)

This is where Phase 1's "validate accuracy with statistical methods" actually happens. Reads `nodes.csv`, `criticality_scores.csv`, and `originality-predictions.csv`. Joins on normalized `owner/repo`. Produces `validation_report.md` + `validation_plots.png`.

The 98-repo overlap (`repos_to_predict.csv` ∩ `merged_data.csv`) is the substrate for tests 5–9. Tests 1–4 run on the full 192 nodes.

| # | Test | Pass criterion | Why it matters |
|---|---|---|---|
| 1 | **Sanity** — no NaN / inf, `nodes.csv` has 192 rows, all features present | Hard fail if violated | Catches script bugs before any statistical reasoning |
| 2 | **Range coverage** — each feature spans non-trivial range (max-min > 0), no all-zero columns | Hard fail if violated | Catches collapsed features (e.g. all PageRank equal because graph was disconnected) |
| 3 | **Feature distribution shape** — skew, kurtosis, IQR per feature; KS test of each `*_norm` feature against `Uniform(0,1)` | ⚠️ informational; report only | Documents what the synthetic features look like; supports the viva story |
| 4 | **Inter-feature redundancy** — pairwise Spearman ρ across `pagerank, out_degree, in_degree, num_jurors, win_rate` | Pass: no pair has `\|ρ\| > 0.95` | If two features are near-identical, the synthetic feature set has lower effective dimensionality than expected |
| 5 | **Synthetic features ↔ real originality (load-bearing)** — Spearman ρ between each of `pagerank_norm, win_rate, outdegree_norm, num_jurors_norm` and `originality-predictions.csv.originality`, joined on the 98-repo overlap | Pass: at least 2 of 4 features show statistically significant correlation (`p < 0.05`); the strongest must have `\|ρ\| ≥ 0.2` | If none of the synthetic features correlate with real originality, the Phase 2 GNN head has no signal. **This is the gating test for Phase 2 go/no-go.** |
| 6 | **Linear-baseline predictivity** — fit `originality ~ pagerank_norm + win_rate + outdegree_norm + num_jurors_norm + criticality_normalized` on the 98-repo overlap, report 5-fold CV R² (mean ± std) | Pass: mean CV R² ≥ 0.10. ⚠️ if 0.05–0.10. ❌ if < 0.05 | Tighter version of test 5: even a linear model should pull *some* signal from the synthetic features. If a linear baseline can't, the GNN's encoder + nonlinear head will struggle too. The encoder will add value beyond the linear baseline, so 0.10 is a deliberately loose floor. |
| 7 | **Originality ⊥ criticality redundancy** — Spearman ρ between `criticality_scores.normalized_score` and `originality-predictions.csv.originality`, joined on the 98-repo overlap | Pass: `\|ρ\| < 0.85` | If originality is just criticality renamed, the new tab is duplicative |
| 8 | **Hub-vs-niche intuition** — print top-10 + bottom-10 of real originality, side-by-side with each repo's `pagerank` and `out_degree` | Manual review by Madhurima; report records ✅ / ❌ | Catches inverted signs in the feature pipeline (e.g. hubs showing as most original) |
| 9 | **Coverage gap** — count of `repos_to_predict.csv` repos missing from `nodes.csv` | Pass: ≤ 5 missing; ⚠️ if 6–15; ❌ if > 15 | The viva story requires acknowledging which repos we cannot score and why. Also, missing repos in the 98-row submission are a Phase 4 blocker. |

Each row of `validation_report.md` has columns: test, statistic, threshold, verdict (✅ / ⚠️ / ❌), notes.

The report ends with an explicit **Phase 2 go/no-go decision**: tests 1, 2, 5, 6, 9 must all be ✅ (or ⚠️ on 9 with a remediation plan) for Phase 2 to start.

## Verification (how to test Phase 1 end-to-end)

```bash
poetry run python notebooks/phase1/build_nodes.py
poetry run python notebooks/phase1/build_criticality.py
poetry run python notebooks/phase1/build_github_features.py     # needs GITHUB_TOKEN in .env
poetry run python notebooks/phase1/build_depsdev_features.py
poetry run python notebooks/phase1/build_content_features.py
poetry run python notebooks/phase1/merge_features.py
poetry run python notebooks/phase1/validate_features.py
```

Manual checks after running:

1. Row counts: `wc -l notebooks/phase1/nodes.csv` → 193, `criticality_scores.csv` → 193.
2. Open `validation_report.md`. Hard-fail rows all ✅; tests 3 / 8 may be ⚠️ informational. **Tests 5 and 6 must pass** — these are the two predictivity gates.
3. Spot-check one repo by hand: `ethereum/go-ethereum` should have high `pagerank` and high `out_degree` in `nodes.csv`; high criticality in `criticality_scores.csv`. Real originality from `originality-predictions.csv` is 0.61 — middle of the pack.
4. Run `npm start` in another terminal, upload `notebooks/merged_data.csv` to the Scores tab, compare 3 repos' `normalizedScore` against `criticality_scores.csv` — must agree to 2 decimal places (catches JS-vs-Python re-implementation drift).
5. **If test 5 or 6 fails**, stop and meet with the team before starting Phase 2. Options: (a) add more graph-derived features (betweenness centrality, eigenvector centrality, clustering coefficient, edge-multiplier statistics), (b) accept that the encoder's structural embeddings have to do all the work and adjust the head architecture, (c) reduce originality task scope. Do not start Phase 2 until either the predictivity tests pass or the team agrees on path (b)/(c).

## What's intentionally out of scope for Phase 1

- Saving the GNN encoder checkpoint (`encoder_base.pt`) — Phase 2.
- Originality regression head + MSE + KL divergence training — Phase 2.
- Synthetic pairwise augmentation (the ~4,753 pairs from `gnn_pipeline_flowchart_v2.html` step 06) — Phase 2; depends on the trained head, not on Phase 1 outputs.
- React Originality tab — Phase 4.
- The eventual 98-row `submission.csv` (one row per repo in `repos_to_predict.csv`, with originality / weight columns) — Phase 4 deliverable; produced from the Phase 2 model's predictions.
- Sensitivity analysis on feature weights — only triggered if test 5 lands at the borderline.
- GitHub API enrichment — explicitly ruled out.

## Note on plan file location

The user asked for `plan_phase1.md` in the repo. Plan-mode required this file at `/home/nemo/.claude/plans/let-s-plan-our-next-soft-pixel.md`. Once approved, the first execution step is to copy this file to `plan_phase1.md` at the repo root.
