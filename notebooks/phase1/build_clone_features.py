"""Phase 2.6 Tier 2 escalation — clone-based repo features.

Shallow-clones each of the 98 target repos and computes signals that GraphQL
cannot give us cheaply:

  - loc_total:        sum of code lines across all source files
  - loc_top_lang:     LOC in dominant language
  - lang_entropy:     Shannon entropy over LOC distribution by language
  - commit_count:     `git rev-list --count HEAD`
  - author_count:     unique committer emails
  - author_entropy:   Shannon entropy over commits-per-author distribution
                      (single-author repos collapse to 0 — likely derivative)
  - author_top1_share: fraction of commits by the most prolific author
  - has_license_file: whether LICENSE / LICENSE.md / LICENSE.txt exists
  - readme_size_kb:   size of README in KB (proxy for documentation effort)

Uses pure-Python LOC counting (extension-based) so neither `tokei` nor `cloc`
is required. Clones go to `~/scratch/repo_clones/owner__name/`.

Output: `notebooks/phase1/clone_features.csv` (98 rows × 10 cols + repo).
"""

import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
TARGET_CSV = ROOT / "repos_to_predict.csv"
OUT_DIR = ROOT / "notebooks" / "phase1"
OUT = OUT_DIR / "clone_features.csv"
SCRATCH = Path.home() / "scratch" / "repo_clones"

URL_RE = re.compile(r"github\.com/([^/\s\"?#]+/[^/\s\"?#]+)")

# Code file extensions worth counting. Skips lockfiles, generated, binary.
CODE_EXTENSIONS = {
    ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".jsx": "JavaScript", ".rs": "Rust", ".go": "Go", ".sol": "Solidity",
    ".vy": "Vyper", ".cairo": "Cairo", ".cpp": "C++", ".cc": "C++", ".cxx": "C++",
    ".c": "C", ".h": "C", ".hpp": "C++", ".hxx": "C++", ".java": "Java",
    ".kt": "Kotlin", ".swift": "Swift", ".rb": "Ruby", ".php": "PHP",
    ".cs": "C#", ".scala": "Scala", ".clj": "Clojure", ".hs": "Haskell",
    ".ml": "OCaml", ".ex": "Elixir", ".exs": "Elixir", ".erl": "Erlang",
    ".lua": "Lua", ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell",
    ".fish": "Shell", ".dart": "Dart", ".asm": "Assembly", ".s": "Assembly",
    ".md": "Markdown", ".rst": "ReST",
}
SKIP_DIRS = {".git", "node_modules", "target", "build", "dist", "out",
             "__pycache__", "venv", ".venv", ".tox", "vendor",
             "third_party", "bower_components", ".next", ".nuxt"}
CLONE_TIMEOUT = 180   # seconds per repo
CLONE_DEPTH = 100      # shallow clones; enough for author/commit stats


def to_owner_repo(url: str) -> str:
    if url is None:
        return ""
    m = URL_RE.search(url)
    return (m.group(1) if m else url).strip("/").lower()


def shannon_entropy(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    e = 0.0
    for c in counts:
        if c <= 0:
            continue
        p = c / total
        e -= p * math.log2(p)
    return e


def clone_repo(owner_repo: str, dest: Path) -> bool:
    """Shallow clone; returns True on success. Skips if dest already valid."""
    if dest.exists() and (dest / ".git").exists():
        return True
    if dest.exists():
        shutil.rmtree(dest)
    url = f"https://github.com/{owner_repo}.git"
    try:
        subprocess.run(
            ["git", "clone", f"--depth={CLONE_DEPTH}", "--single-branch", "--quiet", url, str(dest)],
            check=True, timeout=CLONE_TIMEOUT, capture_output=True,
        )
        return True
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT cloning {owner_repo}")
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        return False
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode("utf-8", errors="ignore")[:200]
        print(f"  FAIL cloning {owner_repo}: {err}")
        return False


def count_loc(repo_root: Path) -> tuple[int, dict[str, int]]:
    """Count code lines per language (by extension). Skips known build dirs."""
    loc_by_lang: Counter[str] = Counter()
    for dirpath, dirnames, filenames in os.walk(repo_root):
        # Prune skip dirs in-place (mutates dirnames for os.walk)
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in CODE_EXTENSIONS:
                continue
            path = Path(dirpath) / fn
            try:
                size = path.stat().st_size
                if size > 5_000_000:  # 5MB — skip generated / vendored mega-files
                    continue
                # Count non-empty, non-pure-whitespace lines
                with open(path, "r", errors="ignore", encoding="utf-8") as f:
                    n = sum(1 for line in f if line.strip())
                loc_by_lang[CODE_EXTENSIONS[ext]] += n
            except (OSError, ValueError):
                continue
    return sum(loc_by_lang.values()), dict(loc_by_lang)


def commit_stats(repo_root: Path) -> tuple[int, list[int]]:
    """Returns (commit_count, list of commit-counts-per-author)."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "log", "--format=%ae"],
            timeout=60, stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore")
        emails = [line.strip() for line in out.splitlines() if line.strip()]
        if not emails:
            return 0, []
        author_counts = Counter(emails)
        return len(emails), list(author_counts.values())
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return 0, []


def has_license_file(repo_root: Path) -> int:
    """Returns 1 if repo has a top-level LICENSE / LICENSE.md / LICENSE.txt."""
    for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE", "LICENCE.md"):
        if (repo_root / name).exists():
            return 1
    return 0


def readme_size_kb(repo_root: Path) -> float:
    for name in ("README.md", "README.MD", "README.rst", "README", "readme.md"):
        f = repo_root / name
        if f.exists():
            try:
                return f.stat().st_size / 1024.0
            except OSError:
                pass
    return 0.0


def extract(owner_repo: str) -> dict:
    dest_name = owner_repo.replace("/", "__")
    dest = SCRATCH / dest_name
    cloned = clone_repo(owner_repo, dest)
    if not cloned:
        return {
            "repo": owner_repo,
            "loc_total": 0, "loc_top_lang": 0, "lang_entropy": 0.0, "lang_count": 0,
            "commit_count": 0, "author_count": 0, "author_entropy": 0.0, "author_top1_share": 1.0,
            "has_license_file": 0, "readme_size_kb": 0.0,
            "clone_ok": 0,
        }
    loc_total, loc_by_lang = count_loc(dest)
    sizes = sorted(loc_by_lang.values(), reverse=True)
    loc_top = sizes[0] if sizes else 0
    lang_ent = shannon_entropy(sizes)
    n_commits, author_counts = commit_stats(dest)
    author_count = len(author_counts)
    author_ent = shannon_entropy(author_counts) if author_counts else 0.0
    top1_share = (max(author_counts) / sum(author_counts)) if author_counts else 1.0
    return {
        "repo": owner_repo,
        "loc_total": loc_total,
        "loc_top_lang": loc_top,
        "lang_entropy": lang_ent,
        "lang_count": len(loc_by_lang),
        "commit_count": n_commits,
        "author_count": author_count,
        "author_entropy": author_ent,
        "author_top1_share": top1_share,
        "has_license_file": has_license_file(dest),
        "readme_size_kb": readme_size_kb(dest),
        "clone_ok": 1,
    }


def main() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    target_df = pl.read_csv(TARGET_CSV)
    repos: list[str] = [
        to_owner_repo(r) for r in target_df["repo"].to_list()
        if to_owner_repo(r)
    ]
    print(f"target repos: {len(repos)}; scratch: {SCRATCH}")

    rows: list[dict] = []
    for i, repo in enumerate(repos, 1):
        t0 = time.time()
        row = extract(repo)
        elapsed = time.time() - t0
        rows.append(row)
        if i % 5 == 0 or i == len(repos):
            print(
                f"  [{i:3d}/{len(repos)}] {repo:50s}  "
                f"loc={row['loc_total']:>7d}  authors={row['author_count']:>3d}  "
                f"author_ent={row['author_entropy']:.2f}  ({elapsed:.1f}s)"
            )

    df = pl.DataFrame(rows)
    df.write_csv(OUT)
    print(f"\nwrote {OUT.relative_to(ROOT)}  ({df.height} rows × {df.width} cols)")
    print(f"clones successful: {int(df['clone_ok'].sum())} / {df.height}")
    print(f"loc_total: min={df['loc_total'].min()}  max={df['loc_total'].max()}  median={df['loc_total'].median()}")
    print(f"author_count: min={df['author_count'].min()}  max={df['author_count'].max()}  median={df['author_count'].median()}")
    print(f"author_entropy: min={df['author_entropy'].min():.2f}  max={df['author_entropy'].max():.2f}  median={df['author_entropy'].median():.2f}")


if __name__ == "__main__":
    main()
