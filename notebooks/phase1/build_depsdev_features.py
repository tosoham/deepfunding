"""Phase 1 — fetch deps.dev project data for all 98 target repos.

deps.dev v3 (no auth) keyed on github.com/{owner}/{repo}. We extract the
OSSF Scorecard summary: overall score + counts of passed / failed / available
checks. Repos deps.dev hasn't indexed (rare new projects) get null fields but
remain in the output so downstream joins stay 1:1 with repos_to_predict.csv.
"""

import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[2]
TARGET_CSV = ROOT / "repos_to_predict.csv"
OUT_DIR = ROOT / "notebooks" / "phase1"
OUT = OUT_DIR / "depsdev_features.csv"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
ENDPOINT = "https://api.deps.dev/v3/projects/{key}"


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def fetch_one(slug: str) -> dict:
    key = urllib.parse.quote(f"github.com/{slug}", safe="")
    url = ENDPOINT.format(key=key)
    out = {
        "repo": slug,
        "ossf_score": None,
        "ossf_checks_total": None,
        "ossf_checks_passed": None,
        "ossf_checks_failed": None,
        "depsdev_stars": None,
        "depsdev_forks": None,
        "depsdev_open_issues": None,
        "indexed": False,
    }
    try:
        r = requests.get(url, timeout=20)
    except requests.exceptions.RequestException:
        return out
    if r.status_code != 200:
        return out
    data = r.json()
    out["depsdev_stars"] = data.get("starsCount")
    out["depsdev_forks"] = data.get("forksCount")
    out["depsdev_open_issues"] = data.get("openIssuesCount")
    sc = data.get("scorecard") or {}
    if sc:
        out["indexed"] = True
        out["ossf_score"] = sc.get("overallScore")
        checks = sc.get("checks") or []
        out["ossf_checks_total"] = len(checks)
        passed = sum(1 for c in checks if (c.get("score") or 0) >= 7)
        failed = sum(1 for c in checks if (c.get("score") or 0) <= 0)
        out["ossf_checks_passed"] = passed
        out["ossf_checks_failed"] = failed
    else:
        out["indexed"] = bool(data)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = pl.read_csv(TARGET_CSV)
    slugs = []
    for url in target["repo"].to_list():
        slug = to_owner_repo(url)
        if "/" in slug:
            slugs.append(slug)
    print(f"querying deps.dev for {len(slugs)} repos")

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_one, slug): slug for slug in slugs}
        done = 0
        for fut in as_completed(futures):
            rows.append(fut.result())
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(slugs)} ...")

    df = pl.DataFrame(rows).sort("repo")
    df.write_csv(OUT)
    n_indexed = df.filter(pl.col("indexed")).height
    n_scored = df.filter(pl.col("ossf_score").is_not_null()).height
    print(f"wrote {df.height} rows -> {OUT.relative_to(ROOT)}")
    print(f"  indexed by deps.dev: {n_indexed}/{df.height}; with OSSF scorecard: {n_scored}/{df.height}")


if __name__ == "__main__":
    main()
