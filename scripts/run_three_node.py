#!/usr/bin/env python3
"""Run three-node oracle on a dataset split."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import dspy

from polymarket_oracle.config import PROJECT_ROOT, configure_dspy_lmstudio, load_search_config
from polymarket_oracle.rule_parser import RuleParser
from polymarket_oracle.retrieval import (
    ControlledRetriever, Wayback, derive_cutoff, ExaBackend, SearXNGBackend, WaybackOnlyBackend
)
from polymarket_oracle.social_retrieval import create_social_backend
from polymarket_oracle.node_resolver import MultiNodeResolver
from polymarket_oracle.grounding_metrics import complete_and_grounded, semantic_f1
from polymarket_oracle.aggregator import WeightedAggregator


def read_jsonl(path):
    """Read JSONL from a Path or file object."""
    if hasattr(path, 'read'):  # Already a file object
        f = path
        close_f = False
    else:
        f = open(path, encoding="utf-8")
        close_f = True

    try:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
    finally:
        if close_f:
            f.close()


def read_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["market_id"] for line in f if line.strip()}


def main():
    parser = argparse.ArgumentParser(description="Run three-node oracle on market split")
    parser.add_argument("--split", choices=["train", "development", "test", "pilot_50"], default="development")
    parser.add_argument("--limit", type=int, help="Limit number of markets to process")
    parser.add_argument("--input", type=Path, help="Input JSONL file")
    parser.add_argument("--output", type=Path, help="Output JSONL file")
    parser.add_argument("--evidence-dir", type=Path, help="Evidence log directory")
    parser.add_argument("--secrets", type=Path, default=PROJECT_ROOT / "config/secrets.toml")
    parser.add_argument("--exa-api-key", help="Exa API key (or use env EXA_API_KEY)")
    parser.add_argument("--searxng-url", help="SearXNG instance URL (e.g., http://localhost:8888)")
    parser.add_argument("--mode", choices=["hybrid", "archive_only"], default="hybrid")
    parser.add_argument("--grounding-threshold", type=float, default=0.7, help="CompleteAndGrounded threshold")
    parser.add_argument("--weights-file", type=Path, help="TOML file with aggregation weights")
    parser.add_argument("--model", help="OpenAI model override")
    args = parser.parse_args()

    # Load LM Studio config and configure DSPy
    lm, lm_config = configure_dspy_lmstudio(args.secrets)
    if args.model:
        lm = dspy.LM(
            f"openai/{args.model}", api_base=lm_config.base_url,
            api_key=lm_config.api_key, model_type="chat",
            temperature=lm_config.temperature, max_tokens=lm_config.max_tokens,
            cache=False,
        )
        dspy.configure(lm=lm, adapter=dspy.JSONAdapter(), track_usage=True)

    # Paths
    if args.split == "pilot_50":
        input_path = args.input or PROJECT_ROOT / "data/pilot_50/model_inputs.jsonl"
    else:
        input_path = args.input or PROJECT_ROOT / f"data/model_inputs/{args.split}.jsonl"

    output_path = args.output or PROJECT_ROOT / f"outputs/three_node_{args.split}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    evidence_dir = args.evidence_dir or PROJECT_ROOT / f"outputs/evidence/{args.split}"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # Initialize web backends. Each channel uses its own backend but all
    # candidates still pass through the same cutoff/archive admission checks.
    search_config = load_search_config(args.secrets)
    exa_api_key = args.exa_api_key or os.environ.get("EXA_API_KEY")
    searxng_url = args.searxng_url or search_config.searxng_url
    if exa_api_key:
        search_backend = ExaBackend(exa_api_key)
    elif searxng_url:
        search_backend = SearXNGBackend(searxng_url)
    else:
        search_backend = WaybackOnlyBackend()

    wayback = Wayback()

    # Social backend (Reddit + Bluesky if available)
    try:
        social_backend = create_social_backend("auto")
    except ImportError:
        print("Warning: No social media backends available (praw/atproto not installed)")
        social_backend = None

    # Initialize modules
    rule_parser = RuleParser()
    aggregator = WeightedAggregator()
    if args.weights_file:
        aggregator.load_weights_from_file(args.weights_file)

    completed = read_completed(output_path)
    processed = 0

    print(f"Processing {args.split} split...")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Evidence dir: {evidence_dir}")
    print(f"Search backend: {type(search_backend).__name__}")
    print(f"Social backend: {type(social_backend).__name__ if social_backend else 'None'}")

    with input_path.open(encoding="utf-8") as source, output_path.open("a", encoding="utf-8") as sink:
        for market in read_jsonl(source):
            market_id = str(market["market_id"])
            if market_id in completed:
                continue

            # Check if market has required fields
            required = ["question", "rules", "outcomes", "closed_at", "topic_suggested", "resolution_task_suggested"]
            if not all(k in market for k in required):
                print(f"  Skipping {market_id}: missing required fields")
                continue

            try:
                # 1. Parse rules
                rule_result = rule_parser(
                    question=market["question"],
                    rules=market["rules"],
                    outcomes=market["outcomes"]
                )
                spec = rule_result.specification

                # 2. Derive cutoff
                cutoff = derive_cutoff(market)

                # 3. Create retriever
                retriever = ControlledRetriever(
                    market=market,
                    cutoff=cutoff,
                    backend={
                        "news": search_backend,
                        "documents": search_backend,
                        "social": social_backend or WaybackOnlyBackend(),
                    },
                    wayback=wayback,
                    evidence_dir=evidence_dir / market_id,
                    mode=args.mode,
                )

                # 4. Run three-node resolution
                multi_resolver = MultiNodeResolver(retriever)
                node_results = multi_resolver(
                    question=market["question"],
                    rules=market["rules"],
                    outcomes=market["outcomes"]
                )

                # 5. Check grounding metrics
                node_resolutions = {
                    "news": node_results.news,
                    "social": node_results.social,
                    "documents": node_results.documents
                }

                grounding_scores = {}
                for channel, resolution in node_resolutions.items():
                    passages = [
                        record.public_view()
                        for record in retriever.records
                        if record.accepted and record.channel == channel
                    ]
                    grounding_scores[channel] = complete_and_grounded(
                        resolution, passages
                    )

                # 6. Aggregate
                topic = market["topic_suggested"]
                task_type = market["resolution_task_suggested"]
                grounding_passes = {
                    channel: score >= args.grounding_threshold
                    for channel, score in grounding_scores.items()
                }
                grounded_resolutions = {
                    channel: resolution
                    for channel, resolution in node_resolutions.items()
                    if grounding_passes[channel]
                }
                aggregated = aggregator.aggregate(grounded_resolutions, topic, task_type)

                # 7. Write output
                row = {
                    "market_id": market_id,
                    "model": lm_config.model,
                    "topic": topic,
                    "task_type": task_type,
                    "rule_specification": spec.model_dump(mode="json"),
                    "node_resolutions": {
                        "news": node_results.news.model_dump(mode="json"),
                        "social": node_results.social.model_dump(mode="json"),
                        "documents": node_results.documents.model_dump(mode="json")
                    },
                    "grounding_scores": grounding_scores,
                    "grounding_passes_threshold": grounding_passes,
                    "aggregated": {
                        "final_outcome": aggregated.final_outcome,
                        "confidence": aggregated.confidence,
                        "node_votes": aggregated.node_votes,
                        "node_confidences": aggregated.node_confidences,
                        "disagreement_score": aggregated.disagreement_score,
                        "weights_used": aggregated.weights_used
                    }
                }
                sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                sink.flush()

                processed += 1
                print(f"[{processed}] {market_id}: {aggregated.final_outcome} (conf={aggregated.confidence:.2f}, dis={aggregated.disagreement_score:.2f})")

                if args.limit and processed >= args.limit:
                    break

            except Exception as e:
                print(f"  ERROR {market_id}: {e}")
                # Write error record
                error_row = {
                    "market_id": market_id,
                    "error": str(e),
                    "error_type": type(e).__name__
                }
                sink.write(json.dumps(error_row, ensure_ascii=False) + "\n")
                sink.flush()

    print(f"Done. Processed {processed} markets.")


if __name__ == "__main__":
    main()
