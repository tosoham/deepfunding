"""Phase 2.6 — novelty-specific feature engineering.

Computes 11 features designed to discriminate novel/original projects from
derivative or boilerplate ones. The Phase 2.5 ablation showed that the 61
existing features (stars/forks/age/OSSF/topic-flags) cannot separate Vyper
(real originality 0.80) from derivative compiler tools (real ~0.40) — both
sit in the same star-bucket and have similar topic flags. The features below
are explicit "uniqueness vs cohort" signals:

  - desc_novelty:        1 − max cosine similarity of description embedding
                          to any other repo in the cohort
  - desc_2nn_distance:   mean cosine distance to the 2 nearest neighbours
                          (more robust than max-only)
  - topic_novelty:       1 − max Jaccard of GitHub topics
  - lang_minority:       1 / count_of_repos_sharing_this_language
  - releases_per_year:   releases_count / max(age_days/365.25, 0.5)
  - recent_active:       last_pushed_days_ago < 90
  - stars_per_year:      stars / max(age_days/365.25, 0.5)
  - license_permissive:  one-hot for {mit, apache-2.0, bsd-*, isc, cc0-1.0}
  - license_copyleft:    one-hot for {gpl-*, agpl-*, lgpl-*, mpl-*}
  - license_other:       one-hot for the literal "other" license_key
  - license_none:        one-hot for null/missing license

Returns: (np.ndarray of shape (98, 11), list[str] feature names)
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl


PERMISSIVE_LICENSES = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0"}
COPYLEFT_LICENSES = {"gpl-3.0", "gpl-2.0", "agpl-3.0", "agpl-1.0", "lgpl-3.0", "lgpl-2.1", "mpl-2.0"}


FEATURE_NAMES = [
    "desc_novelty",
    "desc_2nn_distance",
    "topic_novelty",
    "lang_minority",
    "releases_per_year",
    "recent_active",
    "stars_per_year",
    "license_permissive",
    "license_copyleft",
    "license_other",
    "license_none",
]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def _classify_license(key: str | None) -> tuple[float, float, float, float]:
    """Return (permissive, copyleft, other, none) one-hot."""
    if key is None or key == "" or key == "null":
        return (0.0, 0.0, 0.0, 1.0)
    k = str(key).lower().strip()
    if k == "other":
        return (0.0, 0.0, 1.0, 0.0)
    if k in PERMISSIVE_LICENSES:
        return (1.0, 0.0, 0.0, 0.0)
    if k in COPYLEFT_LICENSES:
        return (0.0, 1.0, 0.0, 0.0)
    # Unknown license keys default to "other" rather than "none".
    return (0.0, 0.0, 1.0, 0.0)


def compute_novelty_features(
    feats: pl.DataFrame,
    raw_text_emb: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Compute the 11 novelty features for the 98 rows in `feats`.

    Args:
      feats: Phase 1 features_merged DataFrame (98 rows). Must contain
             columns: language, license_key, topics, releases_count, age_days,
             last_pushed_days_ago, stars.
      raw_text_emb: (98, 384) L2-normalised sentence-transformer embeddings,
             row-aligned with `feats` (same order as features_merged.csv).

    Returns:
      (X, names) where X is a (98, 11) float32 matrix and names is the
      ordered list of column names.
    """
    n = feats.height
    assert raw_text_emb.shape[0] == n, (
        f"raw_text_emb row count {raw_text_emb.shape[0]} != feats {n}"
    )

    # ── Description novelty (cosine = dot since embeddings are L2-normalised) ──
    sim = raw_text_emb @ raw_text_emb.T  # (98, 98)
    np.fill_diagonal(sim, -np.inf)         # exclude self
    max_sim = sim.max(axis=1)              # max similarity to any other repo
    desc_novelty = 1.0 - max_sim
    # Mean of top-2 cosine distances (1 − sim of 2nd & 3rd most similar)
    sorted_sim = np.sort(sim, axis=1)[:, ::-1]   # descending; col 0 = max
    top2_sim = sorted_sim[:, :2].mean(axis=1)
    desc_2nn_distance = 1.0 - top2_sim

    # ── Topic novelty (Jaccard) ──
    topics_lists = feats["topics"].to_list()
    topic_sets: list[set[str]] = [
        set(t.split("|")) if isinstance(t, str) and t.strip() else set()
        for t in topics_lists
    ]
    topic_novelty = np.zeros(n, dtype=float)
    for i in range(n):
        max_j = 0.0
        for j in range(n):
            if i == j:
                continue
            jx = _jaccard(topic_sets[i], topic_sets[j])
            if jx > max_j:
                max_j = jx
        topic_novelty[i] = 1.0 - max_j

    # ── Language minority (1 / count of repos sharing this language) ──
    languages = feats["language"].to_list()
    lang_counts = Counter(l for l in languages if l is not None and l != "")
    lang_minority = np.array([
        (1.0 / lang_counts[l]) if (l is not None and l != "") else 1.0
        for l in languages
    ], dtype=float)

    # ── Activity ratios ──
    releases = feats["releases_count"].cast(pl.Float64).to_numpy()
    ages_days = feats["age_days"].cast(pl.Float64).to_numpy()
    last_pushed = feats["last_pushed_days_ago"].cast(pl.Float64).to_numpy()
    stars = feats["stars"].cast(pl.Float64).to_numpy()

    age_years_safe = np.maximum(ages_days / 365.25, 0.5)
    # log1p both rate features — raw values span [0, 4128] so a linear
    # StandardScaler would let one outlier (go-ethereum at 4128 stars/yr)
    # dominate the gradient. log1p compresses to ~[0, 8.3].
    releases_per_year = np.log1p(releases / age_years_safe)
    stars_per_year = np.log1p(stars / age_years_safe)
    recent_active = (last_pushed < 90.0).astype(float)

    # ── License one-hots ──
    licenses = feats["license_key"].to_list()
    lic_permissive = np.zeros(n, dtype=float)
    lic_copyleft = np.zeros(n, dtype=float)
    lic_other = np.zeros(n, dtype=float)
    lic_none = np.zeros(n, dtype=float)
    for i, key in enumerate(licenses):
        p, c, o, no = _classify_license(key)
        lic_permissive[i] = p
        lic_copyleft[i] = c
        lic_other[i] = o
        lic_none[i] = no

    X = np.stack([
        desc_novelty,
        desc_2nn_distance,
        topic_novelty,
        lang_minority,
        releases_per_year,
        recent_active,
        stars_per_year,
        lic_permissive,
        lic_copyleft,
        lic_other,
        lic_none,
    ], axis=1).astype(np.float32)
    return X, list(FEATURE_NAMES)


def main() -> None:
    """Standalone CLI: print summary stats + top-novelty repos for sanity check."""
    ROOT = Path(__file__).resolve().parents[2]
    feats = pl.read_csv(ROOT / "notebooks" / "phase1" / "features_merged.csv")
    raw = np.load(ROOT / "notebooks" / "phase2" / "text_embeddings_raw.npy")
    X, names = compute_novelty_features(feats, raw)
    repos = feats["repo"].to_list()

    print(f"novelty features: shape {X.shape}, names: {names}")
    for j, name in enumerate(names):
        col = X[:, j]
        print(f"  {name:24s} min={col.min():.3f} max={col.max():.3f} mean={col.mean():.3f} std={col.std():.3f}")

    print("\ntop-15 repos by desc_novelty (most semantically unique descriptions):")
    order = np.argsort(-X[:, 0])
    for rank, idx in enumerate(order[:15], 1):
        print(f"  {rank:2d}. {repos[idx]:55s} desc_novelty={X[idx, 0]:.3f}")

    print("\ntop-15 repos by topic_novelty (most unique topic sets):")
    order = np.argsort(-X[:, 2])
    for rank, idx in enumerate(order[:15], 1):
        print(f"  {rank:2d}. {repos[idx]:55s} topic_novelty={X[idx, 2]:.3f}")


if __name__ == "__main__":
    main()
