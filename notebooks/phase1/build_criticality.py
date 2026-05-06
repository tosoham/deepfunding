"""Phase 1 — criticality scores from juror comparisons.

Re-implements src/App.js:175 (calculateCriticalityScores) in Python so the
on-disk CSV agrees with what the React Scores tab shows.

Formula: winner += multiplier*10, loser += 2; min-max scaled to 0-100;
tier ladder 80/60/40/20 (Critical/Important/Moderate/Supporting/Peripheral).
"""

import re
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "notebooks" / "merged_data.csv"
OUT_DIR = ROOT / "notebooks" / "phase1"
OUT = OUT_DIR / "criticality_scores.csv"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def tier_for(score: float) -> str:
    if score >= 80:
        return "Critical"
    if score >= 60:
        return "Important"
    if score >= 40:
        return "Moderate"
    if score >= 20:
        return "Supporting"
    return "Peripheral"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(SRC)
    df = (
        df.with_columns(
            [
                pl.col("repo_a").map_elements(to_owner_repo, return_dtype=pl.Utf8),
                pl.col("repo_b").map_elements(to_owner_repo, return_dtype=pl.Utf8),
                pl.col("multiplier").cast(pl.Float64),
                pl.col("choice").cast(pl.Int64),
            ]
        )
        .filter(pl.col("repo_a") != pl.col("repo_b"))
        .filter(pl.col("repo_a").is_not_null() & pl.col("repo_b").is_not_null())
        .with_columns(
            [
                pl.when(pl.col("choice") == 1)
                .then(pl.col("repo_a"))
                .otherwise(pl.col("repo_b"))
                .alias("winner"),
                pl.when(pl.col("choice") == 1)
                .then(pl.col("repo_b"))
                .otherwise(pl.col("repo_a"))
                .alias("loser"),
            ]
        )
    )

    all_repos = sorted(set(df["winner"].to_list()) | set(df["loser"].to_list()))

    wins_agg = (
        df.group_by("winner")
        .agg(
            [
                (pl.col("multiplier") * 10).sum().alias("winner_pts"),
                pl.len().alias("wins"),
                pl.col("multiplier").sum().alias("sum_mult_won"),
            ]
        )
        .rename({"winner": "repo"})
    )
    losses_agg = (
        df.group_by("loser").agg(pl.len().alias("losses")).rename({"loser": "repo"})
    )

    base = (
        pl.DataFrame({"repo": all_repos})
        .join(wins_agg, on="repo", how="left")
        .join(losses_agg, on="repo", how="left")
        .with_columns(
            [
                pl.col("winner_pts").fill_null(0.0),
                pl.col("wins").fill_null(0),
                pl.col("sum_mult_won").fill_null(0.0),
                pl.col("losses").fill_null(0),
            ]
        )
        .with_columns(
            [
                (pl.col("winner_pts") + 2.0 * pl.col("losses")).alias("raw_score"),
                (pl.col("wins") + pl.col("losses")).alias("total_comparisons"),
                pl.when(pl.col("wins") + pl.col("losses") > 0)
                .then(pl.col("wins") / (pl.col("wins") + pl.col("losses")))
                .otherwise(0.0)
                .alias("win_rate"),
                pl.when(pl.col("wins") > 0)
                .then(pl.col("sum_mult_won") / pl.col("wins"))
                .otherwise(0.0)
                .alias("avg_multiplier"),
            ]
        )
    )

    max_raw = base["raw_score"].max() or 1.0
    base = base.with_columns(
        ((pl.col("raw_score") / max_raw) * 100.0).alias("normalized_score")
    )

    base = base.sort("raw_score", descending=True).with_row_index(name="rank", offset=1)
    base = base.with_columns(pl.col("normalized_score").map_elements(tier_for, return_dtype=pl.Utf8).alias("tier"))

    cols = [
        "repo",
        "raw_score",
        "normalized_score",
        "win_rate",
        "avg_multiplier",
        "total_comparisons",
        "wins",
        "rank",
        "tier",
    ]
    base = base.select(cols)
    base.write_csv(OUT)
    print(f"wrote {base.height} rows -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
