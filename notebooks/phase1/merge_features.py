"""Phase 1 — merge graph + GitHub + deps.dev features into one frame.

Outer-joins keyed on lowercase owner/repo. The 98 target repos drive the row set;
graph features (50 repos) are null for the 57 missing-from-graph repos.
"""

import re
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "notebooks" / "phase1"
NODES = PHASE1 / "nodes.csv"
GH = PHASE1 / "github_features.csv"
DD = PHASE1 / "depsdev_features.csv"
CONTENT = PHASE1 / "content_features.csv"
TARGET = ROOT / "repos_to_predict.csv"
OUT = PHASE1 / "features_merged.csv"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def main() -> None:
    target = (
        pl.read_csv(TARGET)
        .with_columns(pl.col("repo").map_elements(to_owner_repo, return_dtype=pl.Utf8))
        .select("repo")
        .unique()
    )
    nodes = pl.read_csv(NODES)
    github = pl.read_csv(GH)
    deps = pl.read_csv(DD)
    content = pl.read_csv(CONTENT)

    merged = (
        target.join(nodes, on="repo", how="left")
        .join(github, on="repo", how="left")
        .join(deps, on="repo", how="left")
        .join(content, on="repo", how="left")
    )

    merged = merged.with_columns(pl.col("repo").is_in(nodes["repo"]).alias("in_graph"))

    merged.write_csv(OUT)
    print(f"wrote {merged.height} rows × {len(merged.columns)} cols -> {OUT.relative_to(ROOT)}")
    print(f"  in graph: {merged.filter(pl.col('in_graph'))['repo'].len()}")
    print(f"  github resolved: {merged.filter(pl.col('stars').is_not_null())['repo'].len()}")
    print(f"  deps.dev indexed: {merged.filter(pl.col('indexed'))['repo'].len()}")


if __name__ == "__main__":
    main()
