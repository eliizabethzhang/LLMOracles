#!/usr/bin/env python3
"""Run the DSPy rule parser over a JSONL market split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import dspy

from polymarket_oracle.config import PROJECT_ROOT, load_openai_config
from polymarket_oracle.rule_parser import RuleParser


def read_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {str(json.loads(line)["market_id"]) for line in handle if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "development", "test"], default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--secrets", type=Path, default=PROJECT_ROOT / "config/secrets.toml")
    args = parser.parse_args()

    input_path = args.input or PROJECT_ROOT / f"data/model_inputs/{args.split}.jsonl"
    output_path = args.output or PROJECT_ROOT / f"outputs/rule_specs_{args.split}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    api_key, model = load_openai_config(args.secrets)
    dspy.configure(lm=dspy.LM(f"openai/{model}", api_key=api_key, reasoning_effort="low"))
    module = RuleParser()
    completed = read_completed(output_path)

    processed = 0
    with input_path.open(encoding="utf-8") as source, output_path.open("a", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            market = json.loads(line)
            market_id = str(market["market_id"])
            if market_id in completed:
                continue
            result = module(
                question=market["question"],
                rules=market["rules"],
                outcomes=market["outcomes"],
            )
            row = {
                "market_id": market_id,
                "model": model,
                "specification": result.specification.model_dump(mode="json"),
            }
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            sink.flush()
            processed += 1
            print(f"[{processed}] parsed market {market_id}")
            if args.limit is not None and processed >= args.limit:
                break


if __name__ == "__main__":
    main()

