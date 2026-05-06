"""Phase 1 — fetch GitHub repo metadata for all 98 target repos via GraphQL.

Single batched POST to the GitHub GraphQL API with one alias per repo. Reads
GITHUB_TOKEN from .env. Public-repo read scope is sufficient.

Output columns (per repo): stars, forks, watchers, age_days, last_pushed_days_ago,
open_issues, language, releases_count, default_branch_commits, license_key.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[2]
TARGET_CSV = ROOT / "repos_to_predict.csv"
OUT_DIR = ROOT / "notebooks" / "phase1"
OUT = OUT_DIR / "github_features.csv"
ENV = ROOT / ".env"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
GRAPHQL = "https://api.github.com/graphql"


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def load_token() -> str:
    if ENV.exists():
        for line in ENV.read_text().splitlines():
            if line.startswith("GITHUB_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("GITHUB_TOKEN", "")


def safe_alias(idx: int) -> str:
    return f"r{idx}"


def build_query(repos: list[tuple[str, str]]) -> str:
    """repos = list of (owner, name); returns aliased multi-query string."""
    parts = []
    for i, (owner, name) in enumerate(repos):
        parts.append(
            f"""{safe_alias(i)}: repository(owner: "{owner}", name: "{name}") {{
              nameWithOwner
              stargazerCount
              forkCount
              watchers {{ totalCount }}
              createdAt
              pushedAt
              openIssues: issues(states: OPEN) {{ totalCount }}
              primaryLanguage {{ name }}
              releases {{ totalCount }}
              defaultBranchRef {{ target {{ ... on Commit {{ history {{ totalCount }} }} }} }}
              licenseInfo {{ key }}
              description
              repositoryTopics(first: 30) {{ nodes {{ topic {{ name }} }} }}
            }}"""
        )
    return "query {\n" + "\n".join(parts) + "\n}"


def days_since(iso: str | None) -> float | None:
    if not iso:
        return None
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    token = load_token()
    if not token:
        sys.exit("GITHUB_TOKEN not found in .env or environment")

    target = pl.read_csv(TARGET_CSV)
    raw_urls = target["repo"].to_list()
    pairs: list[tuple[str, str, str]] = []  # (owner_repo_lc, owner, name)
    for url in raw_urls:
        slug = to_owner_repo(url)
        if "/" not in slug:
            continue
        owner, name = slug.split("/", 1)
        pairs.append((slug, owner, name))
    print(f"querying {len(pairs)} repos via GraphQL")

    rows: list[dict] = []
    BATCH = 15
    headers = {"Authorization": f"bearer {token}", "Content-Type": "application/json"}

    for start in range(0, len(pairs), BATCH):
        chunk = pairs[start : start + BATCH]
        query = build_query([(o, n) for _, o, n in chunk])
        for attempt in range(5):
            try:
                r = requests.post(GRAPHQL, headers=headers, json={"query": query}, timeout=45)
            except requests.exceptions.RequestException as e:
                print(f"  network error: {e}, retry {attempt + 1}/5")
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                break
            print(f"  HTTP {r.status_code}, retry {attempt + 1}/5 ...")
            time.sleep(2 ** attempt)
        else:
            sys.exit(f"GraphQL failed after retries: {r.status_code} {r.text[:200]}")

        body = r.json()
        if "errors" in body:
            # Aliased repos that don't exist surface as `errors` entries with a path; we keep going
            print(f"  {len(body['errors'])} per-repo errors in this batch (likely renamed/deleted repos)")

        data = body.get("data") or {}
        for i, (slug, owner, name) in enumerate(chunk):
            node = data.get(safe_alias(i))
            base = {
                "repo": slug,  # ORIGINAL target slug — used as join key
                "github_resolved": None,
                "stars": None,
                "forks": None,
                "watchers": None,
                "age_days": None,
                "last_pushed_days_ago": None,
                "open_issues": None,
                "language": None,
                "releases_count": None,
                "default_branch_commits": None,
                "license_key": None,
                "description": None,
                "topics": None,
            }
            if node is None:
                rows.append(base)
                continue
            try:
                commits = node["defaultBranchRef"]["target"]["history"]["totalCount"]
            except (KeyError, TypeError):
                commits = None
            topics_nodes = ((node.get("repositoryTopics") or {}).get("nodes") or [])
            topics = [(t.get("topic") or {}).get("name") for t in topics_nodes]
            topics = [t for t in topics if t]
            base.update(
                {
                    "github_resolved": node["nameWithOwner"].lower(),
                    "stars": node.get("stargazerCount"),
                    "forks": node.get("forkCount"),
                    "watchers": (node.get("watchers") or {}).get("totalCount"),
                    "age_days": days_since(node.get("createdAt")),
                    "last_pushed_days_ago": days_since(node.get("pushedAt")),
                    "open_issues": (node.get("openIssues") or {}).get("totalCount"),
                    "language": (node.get("primaryLanguage") or {}).get("name"),
                    "releases_count": (node.get("releases") or {}).get("totalCount"),
                    "default_branch_commits": commits,
                    "license_key": (node.get("licenseInfo") or {}).get("key"),
                    "description": node.get("description"),
                    "topics": "|".join(topics) if topics else "",
                }
            )
            rows.append(base)
        print(f"  batch {start // BATCH + 1}: {len(chunk)} repos processed (cum {len(rows)})")

    df = pl.DataFrame(rows)
    df.write_csv(OUT)
    n_resolved = df.filter(pl.col("stars").is_not_null()).height
    print(f"wrote {df.height} rows -> {OUT.relative_to(ROOT)} ({n_resolved} resolved, {df.height - n_resolved} unresolved)")


if __name__ == "__main__":
    main()
