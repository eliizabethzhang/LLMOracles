#!/usr/bin/env python3
"""Run the evidence-grounded DSPy oracle with LM Studio and controlled search."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

from polymarket_oracle.config import (
    DEFAULT_SECRETS,
    PROJECT_ROOT,
    configure_dspy_lmstudio,
    env_flag,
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
    parser.add_argument(
        "--errors",
        type=Path,
        default=None,
        help="JSONL file for per-market failures; defaults beside --output.",
    )
    args = parser.parse_args()

    if args.errors is None:
        args.errors = args.output.with_name("errors.jsonl")

    # IMPORTANT: create directories before opening SQLite/output files
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_db.parent.mkdir(parents=True, exist_ok=True)
    args.errors.parent.mkdir(parents=True, exist_ok=True)

    search_config = load_search_config(args.secrets)
    allow_live_fallback = env_flag("ORACLE_ALLOW_LIVE_FALLBACK", False)
    print(
        f"[search] provider={search_config.provider}; "
        "archived-page cutoff verification enabled; "
        f"live-page fallback={allow_live_fallback}",
        flush=True,
    )

    if search_config.serper_api_key:
        os.environ["SERPER_API_KEY"] = search_config.serper_api_key

    # Import after setting the key because retrieval snapshots it on import.
    from polymarket_oracle import controlled_retrieval as retrieval_module
    from polymarket_oracle.controlled_retrieval import ControlledWebRetriever
    from polymarket_oracle.evidence_grounded_oracle import (
        EvidenceGroundedOracle,
    )

    retrieval_module.SERPER_API_KEY = (
        search_config.serper_api_key or None
    )

    _, lm_config = configure_dspy_lmstudio(args.secrets)

    retriever = ControlledWebRetriever(
        audit_db=str(args.audit_db),
        search_provider=search_config.provider,
        searxng_url=search_config.searxng_url or None,
        exa_api_key=search_config.exa_api_key or None,
        allow_live_fallback=allow_live_fallback,
    )

    oracle = EvidenceGroundedOracle(
        retriever,
        top_k_per_query=args.top_k,
    )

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

            if market_id not in cutoffs:
                raise ValueError(
                    f"Missing frozen evidence cutoff for market {market_id}"
                )

            inference_market = {
                **market,
                "evidence_cutoff": cutoffs[market_id],
            }

            try:
                result = oracle.run(inference_market)
            except Exception as exc:
                error_record = {
                    "market_id": market_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                with args.errors.open("a", encoding="utf-8") as error_sink:
                    error_sink.write(
                        json.dumps(error_record, ensure_ascii=False, sort_keys=True)
                        + "\n"
                    )
                processed += 1
                print(
                    f"[{processed}/{args.limit}] failed {market_id}: "
                    f"{type(exc).__name__}: {exc}"
                )
                if processed >= args.limit:
                    break
                continue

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
