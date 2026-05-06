"""Phase 1 — content features from GitHub topics + description + language.

Aggregates the sparse repositoryTopics into thematic flags, one-hots the
top-6 primary languages, and adds topic-count + description-length scalars.
Reads notebooks/phase1/github_features.csv, writes content_features.csv.
"""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "notebooks" / "phase1"
SRC = PHASE1 / "github_features.csv"
OUT = PHASE1 / "content_features.csv"

# Thematic topic groupings (lowercased, exact-match against a topic name)
THEMES: dict[str, set[str]] = {
    "has_zk": {
        "zero-knowledge", "zero-knowledge-proofs", "zkp", "zk-snark", "zk-snarks",
        "snark", "plonk", "halo", "halo2", "plonky", "plonky3", "zkml", "snarks",
        "snark-verifier", "stark", "starks", "groth16",
    },
    "has_compiler_or_lang": {
        "compiler", "compilers", "language", "vyper", "solidity", "fe-lang",
        "smart-contract-language", "interpreter", "lexer", "parser", "ast",
    },
    "has_crypto": {
        "cryptography", "elliptic-curves", "bls", "bls-signature", "bls-signatures",
        "bn254", "secp256k1", "pairing", "ecc", "eddsa", "hash-to-curve", "crypto",
        "ed25519", "elliptic-curve", "curves",
    },
    "has_consensus": {
        "beacon-chain", "eth2-clients", "consensus", "consensus-client",
        "validator", "ethereum-client", "execution-layer", "ethereum-consensus",
        "consensus-layer", "casper", "proof-of-stake",
    },
    "has_mev": {
        "mev", "mev-boost", "flashbots", "builder", "block-builder",
    },
    "has_devtool": {
        "developer-tools", "hardhat", "foundry", "debugger", "ide", "tooling",
        "smart-contract-tools", "framework", "testing", "lint", "linter",
        "static-analysis", "formal-verification",
    },
    "has_l2": {
        "layer2", "rollup", "rollups", "optimism", "arbitrum", "scaling",
        "scaling-solution", "zkevm", "op-stack",
    },
    "has_smart_contracts": {
        "smart-contracts", "smart-contract", "evm", "abi", "erc20", "erc721",
        "erc1155", "erc-20", "erc-721", "defi",
    },
}

TOP_LANGS = ["Rust", "TypeScript", "Go", "Python", "C++", "Java"]

# Description-text keyword groups. A repo's description is matched
# case-insensitively against these word sets.
DESC_KEYWORDS: dict[str, set[str]] = {
    "desc_implementation": {
        "implementation", "client", "node", "vm", "interpreter", "execution",
    },
    "desc_compiler_lang": {
        "compiler", "language", "compile", "transpiler", "intermediate-representation",
    },
    "desc_standard": {
        "specification", "spec", "specs", "standard", "standards", "reference",
        "eip", "erc", "rfc",
    },
    "desc_library": {
        "library", "libraries", "package", "module", "sdk", "toolkit", "binding",
        "bindings", "wrapper",
    },
    "desc_proof": {
        "proof", "verifier", "verification", "scorecard", "prover",
        "snark", "stark", "zero-knowledge", "zk-snark",
    },
    "desc_consensus": {
        "consensus", "beacon", "validator", "staking", "fork-choice",
    },
    "desc_security": {
        "security", "audit", "verifier", "scorecard", "fuzzer", "static-analysis",
    },
    "desc_aggregator": {
        "monitor", "explorer", "dashboard", "indexer", "aggregator", "tracker",
    },
}


def main() -> None:
    df = pl.read_csv(SRC)

    # topic_set per row (Polars Object dtype isn't ideal — use python loop)
    topic_lists: list[list[str]] = []
    for t in df["topics"].to_list():
        if not t or not isinstance(t, str):
            topic_lists.append([])
        else:
            topic_lists.append([s.strip().lower() for s in t.split("|") if s.strip()])

    rows: list[dict] = []
    for repo, topics, lang, desc in zip(
        df["repo"].to_list(),
        topic_lists,
        df["language"].to_list(),
        df["description"].to_list(),
    ):
        topic_set = set(topics)
        row: dict = {"repo": repo}
        for theme, members in THEMES.items():
            row[theme] = int(bool(topic_set & members))
        for L in TOP_LANGS:
            key = "lang_" + L.lower().replace("+", "p").replace(" ", "_")
            row[key] = int(lang == L)
        row["topics_count"] = len(topic_set)
        row["description_length"] = len(desc) if isinstance(desc, str) else 0
        row["description_word_count"] = (
            len(desc.split()) if isinstance(desc, str) and desc.strip() else 0
        )
        row["has_description"] = int(bool(isinstance(desc, str) and desc.strip()))
        # Description keyword flags — case-insensitive whole-word substring match
        desc_lower = desc.lower() if isinstance(desc, str) else ""
        for group, words in DESC_KEYWORDS.items():
            row[group] = int(any(w in desc_lower for w in words))
        rows.append(row)

    out = pl.DataFrame(rows)
    out.write_csv(OUT)
    print(f"wrote {out.height} rows × {len(out.columns)} cols -> {OUT.relative_to(ROOT)}")
    # Quick coverage report
    flag_cols = [c for c in out.columns if c.startswith("has_") or c.startswith("lang_")]
    for c in flag_cols:
        print(f"  {c}: {int(out[c].sum())} repos flagged")


if __name__ == "__main__":
    main()
