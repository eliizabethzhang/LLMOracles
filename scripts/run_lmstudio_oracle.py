#!/usr/bin/env python3
"""Run the evidence-grounded DSPy oracle with LM Studio and controlled search."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from polymarket_oracle.config import (
    DEFAULT_SECRETS,
    PROJECT_ROOT,
    configure_dspy_lmstudio,
    load_search_config,
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/model_inputs/train.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/lmstudio_oracle/predictions.jsonl",
    )
    parser.add_argument(
        "--audit-db",
        type=Path,
        default=PROJECT_ROOT
        / "outputs/lmstudio_oracle/retrieval_audit.sqlite3",
    )
    parser.add_argument("--secrets", type=Path, default=DEFAULT_SECRETS)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--extract-workers", type=int, default=1)
    parser.add_argument(
        "--enforce-cutoff", action="store_true",
        help="Restrict sources to those archived/published by the market cutoff.",
    )
    args = parser.parse_args()

    # IMPORTANT: create directories before opening SQLite/output files
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_db.parent.mkdir(parents=True, exist_ok=True)

    search_config = load_search_config(args.secrets)

    if search_config.serper_api_key:
        os.environ["SERPER_API_KEY"] = search_config.serper_api_key

    # Import after setting the key because retrieval snapshots it on import.
    from polymarket_oracle import controlled_retrieval as retrieval_module
    from polymarket_oracle.fast_retrieval import FastControlledWebRetriever
    from polymarket_oracle.evidence_grounded_oracle import (
        EvidenceGroundedOracle,
    )

    retrieval_module.SERPER_API_KEY = (
        search_config.serper_api_key or None
    )

    _, lm_config = configure_dspy_lmstudio(args.secrets)

    retriever = FastControlledWebRetriever(
        audit_db=str(args.audit_db),
        search_provider=search_config.provider,
        searxng_url=search_config.searxng_url or None,
        allow_live_fallback=True,
        enforce_cutoff=args.enforce_cutoff,
    )

    oracle = EvidenceGroundedOracle(
        retriever,
        top_k_per_query=args.top_k,
        extract_workers=args.extract_workers,
        require_cutoff=args.enforce_cutoff,
    )

    cutoffs = {}
    if args.enforce_cutoff:
        cutoffs = {
            str(row["market_id"]): row["evidence_cutoff"]
            for row in read_jsonl(
                PROJECT_ROOT / "data/evidence_cutoffs.jsonl"
            )
        }

    completed = set()

    if args.output.exists():
        completed = {
            str(row["market_id"])
            for row in read_jsonl(args.output)
        }

    processed = 0

    with args.output.open("a", encoding="utf-8") as sink:
        for market in read_jsonl(args.input):
            market_id = str(market["market_id"])

            if market_id in completed:
                continue

            if args.enforce_cutoff:
                if market_id not in cutoffs:
                    raise ValueError(
                        f"Missing frozen evidence cutoff for market {market_id}"
                    )
                inference_market = {
                    **market,
                    "evidence_cutoff": cutoffs[market_id],
                }
            else:
                inference_market = dict(market)

            result = oracle.run(inference_market)

            result["model"] = lm_config.model
            result["lm_base_url"] = lm_config.base_url

            sink.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            sink.flush()

            processed += 1

            print(
                f"[{processed}/{args.limit}] "
                f"resolved {market_id}: "
                f"{result['resolution']['outcome']}"
            )

            if processed >= args.limit:
                break


if __name__ == "__main__":
    main()