# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

DeepFunding is a tool for computing criticality / funding-priority scores for Ethereum-ecosystem GitHub repositories from pairwise human comparisons (`repo_a`, `repo_b`, `choice`, `multiplier`). It has three loosely coupled pieces that share the same dataset format:

1. **React frontend** (`src/`, port 3000) — interactive dashboard that uploads / generates comparison data and visualises scores, funding tiers, and a force-directed dependency graph.
2. **Flask GNN backend** (`gnn_api.py`, port 5050) — trains a PyTorch Geometric SAGE model on the comparisons and returns a learned ranking. The frontend's "GNN Ranking" tab polls this service.
3. **Notebooks** (`notebooks/`) — Polars / NetworkX exploratory pipeline producing `merged_data.csv` and `dependency_graph_clean.html` from the dated dataset snapshots.

The three pieces have **separate dependency stacks** (npm, `requirements_gnn.txt`, Poetry) and you have to install each one independently.

## Common commands

Frontend (npm):
```bash
npm install
npm start                # dev server on :3000
npm run build
npm test                 # react-scripts / Jest — no tests currently exist
npm test -- --watchAll=false MyFile.test.js   # run a single test file
```

Backend (GNN API — minimal env, just enough to serve the model):
```bash
pip install -r requirements_gnn.txt
python gnn_api.py        # binds 0.0.0.0:5050
```

Notebook / data-pipeline env (Poetry, requires **Python ≥3.12** and `cupy-cuda12x` ⇒ CUDA 12 GPU; this is the heavy env, separate from the GNN API):
```bash
poetry install
poetry run jupyter lab
poetry run python notebooks/dependency_graph_generator.py   # regenerates merged_data.csv + dependency_graph_clean.html
```

The npm scripts `generate-data`, `calculate-scores`, and `analyze` point to files (`scripts/generateData.js`, etc.) that are **currently empty stubs** — they will run but do nothing. The actual generation / scoring logic lives inside `src/App.js`.

## Architecture notes worth knowing up front

**`src/App.js` is the app.** It's a ~1100-line single component (`DeepFundingAnalyzer`) holding all state, all six tabs (`generate`, `scores`, `funding`, `visualizations`, `graph`, `gnn`), the canvas force-directed graph renderer, and the inline implementations of `calculateCriticalityScores` / `calculateFundingPriorities` / `calculateFundingAmount`. The only extracted child is `src/components/GNNRankingTab.js`. `src/utils/scoreCalculator.js` and `src/utils/fundingCalculator.js` exist but are **empty** — don't import from them, and prefer extracting from App.js into them rather than adding more inline logic.

**Two copies of `SEED_REPOS`.** The 45-repo seed list is hard-coded both at the top of `src/App.js` and in `src/utils/constants.js`. If you change one, change the other (or consolidate).

**Frontend ↔ backend contract.** `GNNRankingTab.js` hits `http://localhost:5050/api/gnn` with three endpoints:
- `POST /api/gnn/train` — accepts either multipart `file` (CSV) or JSON `{ rows: [...] }`. Kicks off a background `threading.Thread`; returns 202 immediately, 409 if training is already running.
- `GET /api/gnn/status` — returns the shared `_state` dict (`status`, `progress`, `log[]`, `results`, `error`). Frontend polls every 1.5s while `status === 'training'`.
- `POST /api/gnn/predict` — **stub, returns 501**. There is no model persistence; the trained model only lives inside the training thread's local scope. If you need predict, you'll need to add caching to `gnn_api.py`.

The required CSV columns (case-insensitive, normalised on load) are `repo_a, repo_b, choice, multiplier`; `juror` is optional. `repo_a` / `repo_b` may be full GitHub URLs — both backend (`gnn_api.py`) and frontend (`App.js` upload handler) strip them to `owner/repo` form via the same regex.

**Datasets.** `dataset/` holds the original (Sep 2025) snapshot. `notebooks/dataset_Sep_9_2025/` and `notebooks/dataset_Oct_9_2025/` are dated snapshots used by the notebook pipeline; `dependency_graph_generator.py` concatenates them diagonally into `merged_data.csv`. `private_leaderboard*.csv` lives only in the Oct snapshot.

**GPU.** `gnn_api.py` uses CUDA if available else CPU (auto-detect, no flag). The Poetry env pins `cupy-cuda12x` so notebooks assume CUDA 12; the GNN API does not depend on cupy.
