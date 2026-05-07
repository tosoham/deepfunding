"""Phase 2.6 Tier 2 — code-level repository features via GitHub GraphQL.

Hypothesis: originality correlates with `isFork=False`, low `templateRepository`
references, large `mentionableUsers` count (collaborative original work), and
medium-large `diskUsage` (real codebase, not a stub). The Tier 1 novelty
features (description-uniqueness vs cohort) had |r| < 0.20 with the originality
labels — fork status and contributor count are likely stronger originality
signals because they directly reflect whether the project is a derivative.

This script is GraphQL-only — no `git clone` required. If we still need more
signal after this, a follow-up `build_clone_features.py` would add LOC and
commit-author entropy.

Output: notebooks/phase1/code_features.csv with columns:
  repo, is_fork, disk_usage_kb, mentionable_users, is_archived, is_template,
  has_template_repo, merged_prs, is_in_organization, default_branch_protected,
  vulnerability_alerts_enabled
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[2]
TARGET_CSV = ROOT / "repos_to_predict.csv"
OUT_DIR = ROOT / "notebooks" / "phase1"
OUT = OUT_DIR / "code_features.csv"
ENV = ROOT / ".env"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")
GRAPHQL = "https://api.github.com/graphql"
BATCH = 15
MAX_RETRIES = 3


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
    parts = []
    for i, (owner, name) in enumerate(repos):
        # NOTE: a few of these fields require the token to have repo:read.
        # vulnerabilityAlerts is restricted to admin scope on private repos
        # but readable on public ones with read scope.
        parts.append(f"""{safe_alias(i)}: repository(owner: "{owner}", name: "{name}") {{
              nameWithOwner
              isFork
              isArchived
              isTemplate
              isInOrganization
              diskUsage
              mentionableUsers {{ totalCount }}
              parent {{ nameWithOwner }}
              templateRepository {{ nameWithOwner }}
              pullRequests(states: MERGED) {{ totalCount }}
              issues(states: CLOSED) {{ totalCount }}
              forks {{ totalCount }}
              languages(first: 20, orderBy: {{field: SIZE, direction: DESC}}) {{
                edges {{ size node {{ name }} }}
              }}
            }}""")
    return "query {\n" + "\n".join(parts) + "\n}"


def post_graphql(token: str, query: str) -> dict:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(GRAPHQL, json={"query": query}, headers=headers, timeout=60)
            if r.status_code != 200:
                # 502/503 Bad Gateway → retry; otherwise break with raise.
                if r.status_code in (502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"GraphQL HTTP {r.status_code}: {r.text[:300]}")
            return r.json()
        except (requests.RequestException, RuntimeError) as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GraphQL POST failed after {MAX_RETRIES} retries: {last_err}")


def shannon_entropy(sizes: list[int]) -> float:
    total = sum(sizes)
    if total <= 0:
        return 0.0
    import math
    e = 0.0
    for s in sizes:
        if s <= 0:
            continue
        p = s / total
        e -= p * math.log2(p)
    return e


def parse_repo(payload: dict | None) -> dict:
    if payload is None:
        return {
            "is_fork": 0, "is_archived": 0, "is_template": 0,
            "is_in_organization": 0, "disk_usage_kb": 0,
            "mentionable_users": 0, "has_template_repo": 0,
            "merged_prs": 0, "closed_issues": 0, "fork_count": 0,
            "lang_entropy": 0.0, "lang_count": 0,
        }
    langs = (payload.get("languages") or {}).get("edges") or []
    lang_sizes = [int(e["size"]) for e in langs if e and e.get("size") is not None]
    return {
        "is_fork": 1 if payload.get("isFork") else 0,
        "is_archived": 1 if payload.get("isArchived") else 0,
        "is_template": 1 if payload.get("isTemplate") else 0,
        "is_in_organization": 1 if payload.get("isInOrganization") else 0,
        "disk_usage_kb": int(payload.get("diskUsage") or 0),
        "mentionable_users": int((payload.get("mentionableUsers") or {}).get("totalCount") or 0),
        "has_template_repo": 1 if payload.get("templateRepository") else 0,
        "merged_prs": int((payload.get("pullRequests") or {}).get("totalCount") or 0),
        "closed_issues": int((payload.get("issues") or {}).get("totalCount") or 0),
        "fork_count": int((payload.get("forks") or {}).get("totalCount") or 0),
        "lang_entropy": shannon_entropy(lang_sizes),
        "lang_count": len(lang_sizes),
    }


def main() -> None:
    token = load_token()
    if not token:
        sys.exit("GITHUB_TOKEN not set (.env or env var)")

    target_df = pl.read_csv(TARGET_CSV)
    repos: list[str] = [
        to_owner_repo(r) for r in target_df["repo"].to_list()
        if to_owner_repo(r)
    ]
    print(f"target repos: {len(repos)}")

    rows: list[dict] = []
    for batch_start in range(0, len(repos), BATCH):
        batch = repos[batch_start:batch_start + BATCH]
        owner_name = [(r.split("/", 1)[0], r.split("/", 1)[1]) for r in batch]
        query = build_query(owner_name)
        resp = post_graphql(token, query)
        if "errors" in resp and resp["errors"]:
            err_paths = [(e.get("path") or [None])[0] for e in resp["errors"]]
            print(f"  batch {batch_start//BATCH + 1}: GraphQL warnings on aliases: {err_paths[:5]}")
        data = resp.get("data") or {}
        for i, repo in enumerate(batch):
            payload = data.get(safe_alias(i))
            row = {"repo": repo, **parse_repo(payload)}
            rows.append(row)
        print(f"  batch {batch_start//BATCH + 1}: {len(batch)} repos done (cumulative={len(rows)})")
        time.sleep(0.5)

    df = pl.DataFrame(rows)
    df.write_csv(OUT)
    print(f"\nwrote {OUT.relative_to(ROOT)}  ({df.height} rows × {df.width} cols)")
    print(f"columns: {df.columns}")
    # Quick sanity stats
    print(f"\nis_fork=True: {int(df['is_fork'].sum())} / {df.height}")
    print(f"is_archived=True: {int(df['is_archived'].sum())} / {df.height}")
    print(f"has_template_repo=True: {int(df['has_template_repo'].sum())} / {df.height}")
    print(f"is_template=True: {int(df['is_template'].sum())} / {df.height}")
    print(f"disk_usage_kb: min={df['disk_usage_kb'].min()}  max={df['disk_usage_kb'].max()}  median={df['disk_usage_kb'].median()}")
    print(f"mentionable_users: min={df['mentionable_users'].min()}  max={df['mentionable_users'].max()}  median={df['mentionable_users'].median()}")


if __name__ == "__main__":
    main()
