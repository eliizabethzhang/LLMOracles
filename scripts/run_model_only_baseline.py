#!/usr/bin/env python3
"""Prepare, run, and evaluate a label-isolated model-only oracle baseline."""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time
from pathlib import Path

from openai import OpenAI
from polymarket_oracle.config import PROJECT_ROOT, load_lmstudio_config


BASELINE = PROJECT_ROOT / "outputs/model_only_50"
INPUT_FILE = PROJECT_ROOT / "data/pilot_50/model_inputs.jsonl"
LABEL_FILE = PROJECT_ROOT / "data/pilot_50/labels_DO_NOT_SEND_TO_MODEL.jsonl"
OUTPUT_FILE = BASELINE / "predictions.jsonl"
ERROR_FILE = BASELINE / "errors.jsonl"
REPORT_FILE = BASELINE / "metrics.json"
# MODEL = "google/gemma-4-12b-qat"
# MODEL = "unsloth/deepseek-v4-flash-0731"
MODEL = "qwen3.5-4b-claude-4.6-opus-reasoning-distilled"


SYSTEM_PROMPT = """
You are the model-only baseline for a prediction-market resolution study.

Resolve the market using only the supplied question, rules, outcomes, and close
time plus facts already present in your model parameters. You have no evidence
records and must not claim to have searched, browsed, queried an API, inspected
a settlement page, or accessed any source outside the prompt.

Follow the market rules literally. Select an outcome only when you recall a
specific result or can establish it by valid logical rule application. General
world knowledge, plausibility, priors, and failure to recall a qualifying event
are insufficient.

For a negative or "No" resolution, absence of knowledge is never evidence that
the event did not happen. Select the negative outcome only when you affirmatively
know the condition failed, know a mutually exclusive alternative occurred, or
can prove the requested condition became logically impossible. Otherwise abstain.

The markets occur after the model's stated knowledge cutoff. Therefore you
should normally abstain unless the result is genuinely contained in model
parameters or follows logically from the supplied rules. Do not guess.

If abstaining, selected_outcome must be the empty string, knowledge_basis must be
"insufficient_information", and confidence must be at most 0.49. If answering,
selected_outcome must exactly equal one supplied outcome. Confidence means the
probability that the selected outcome matches the market's rule-defined result.
Return only the required structured output.
""".strip()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def prepare() -> None:
    BASELINE.mkdir(parents=True, exist_ok=True)
    markets = read_jsonl(INPUT_FILE)
    labels = read_jsonl(LABEL_FILE)
    if len(markets) != 50 or len(labels) != 50:
        raise ValueError(f"Expected 50 pilot markets and labels, got {len(markets)} and {len(labels)}")
    if {str(r["market_id"]) for r in markets} != {str(r["market_id"]) for r in labels}:
        raise ValueError("Pilot market and label IDs do not match")
    manifest = {
        "model": MODEL,
        "records": 50,
        "split": "train",
        "source_freeze": "frozen_4000_v4_reviewed_70_15_15_2026-12-03",
        "input_file": INPUT_FILE.name,
        "label_file": LABEL_FILE.name,
        "label_isolation": "The run command reads only pilot_50_model_inputs.jsonl.",
        "purpose": "Model-only, no-retrieval baseline on the frozen training pilot.",
    }
    (BASELINE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def output_schema(outcomes: list[str]) -> dict:
    return {
        "type": "json_schema",
        "name": "market_resolution",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "selected_outcome": {"type": "string", "enum": [""] + outcomes},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "abstain": {"type": "boolean"},
                "knowledge_basis": {
                    "type": "string",
                    "enum": ["specific_recalled_fact", "logical_rule_application", "insufficient_information"],
                },
                "negative_resolution_basis": {
                    "type": "string",
                    "enum": [
                        "not_applicable", "known_condition_failed", "known_alternative_occurred",
                        "logically_impossible", "insufficient_information",
                    ],
                },
                "rule_interpretation": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": [
                "selected_outcome", "confidence", "abstain", "knowledge_basis",
                "negative_resolution_basis", "rule_interpretation", "reason",
            ],
            "additionalProperties": False,
        },
    }


def build_prompt(market: dict) -> str:
    allowed = {
        "question": market["question"],
        "rules": market["rules"],
        "outcomes": market["outcomes"],
        "close_time": market["closed_at"],
    }
    return json.dumps(allowed, ensure_ascii=False, indent=2)


def validate_result(result: dict, outcomes: list[str]) -> None:
    if result["abstain"]:
        if result["selected_outcome"] != "":
            raise ValueError("Abstention must have an empty selected_outcome")
        if result["knowledge_basis"] != "insufficient_information":
            raise ValueError("Abstention must use insufficient_information")
        if result["confidence"] > 0.49:
            raise ValueError("Abstention confidence must be at most 0.49")
        if result["negative_resolution_basis"] != "insufficient_information":
            raise ValueError("Abstention must use an insufficient-information negative basis")
    else:
        if result["selected_outcome"] not in outcomes:
            raise ValueError(f"Outcome {result['selected_outcome']!r} is not in {outcomes!r}")
        if result["knowledge_basis"] == "insufficient_information":
            raise ValueError("Answered prediction cannot use insufficient_information")
        affirmative_negative_bases = {
            "known_condition_failed", "known_alternative_occurred", "logically_impossible",
        }
        if result["selected_outcome"] == "No" and result["negative_resolution_basis"] not in affirmative_negative_bases:
            raise ValueError("A No resolution requires an affirmative negative-resolution basis")
        if result["selected_outcome"] != "No" and result["negative_resolution_basis"] != "not_applicable":
            raise ValueError("A non-No resolution must use not_applicable")


def resolve_market(client: OpenAI, market: dict, model: str) -> tuple[dict, dict]:
    schema = output_schema(market["outcomes"])
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(market)},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {k: schema[k] for k in ("name", "strict", "schema")},
        },
        temperature=0,
        max_tokens=1200,
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("LM Studio returned an empty response")
    result = json.loads(content)
    validate_result(result, market["outcomes"])
    usage = {
        "input_tokens": getattr(response.usage, "prompt_tokens", None),
        "output_tokens": getattr(response.usage, "completion_tokens", None),
        "total_tokens": getattr(response.usage, "total_tokens", None),
    }
    return result, usage


def run(model: str | None, limit: int | None, max_attempts: int) -> None:
    prepare()
    config = load_lmstudio_config()
    model = model or config.model
    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    markets = read_jsonl(INPUT_FILE)
    if limit is not None:
        markets = markets[:limit]
    completed = {str(r["market_id"]) for r in read_jsonl(OUTPUT_FILE)} if OUTPUT_FILE.exists() else set()
    for index, market in enumerate(markets, start=1):
        mid = str(market["market_id"])
        if mid in completed:
            continue
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                result, usage = resolve_market(client, market, model)
                row = {"market_id": mid, "model": model, **result, "usage": usage}
                with OUTPUT_FILE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    f.flush()
                print(f"[{index}/{len(markets)}] {mid}: {result['selected_outcome'] or 'ABSTAIN'} ({result['confidence']:.2f})")
                last_error = None
                break
            except Exception as exc:  # API, incomplete response, or local contract failure
                last_error = exc
                if attempt < max_attempts:
                    time.sleep(min(8.0, (2 ** (attempt - 1)) + random.random()))
        if last_error is not None:
            error = {"market_id": mid, "error_type": type(last_error).__name__, "error": str(last_error)}
            with ERROR_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(error, ensure_ascii=False) + "\n")
            print(f"ERROR {mid}: {last_error}")


def expected_calibration_error(scored: list[dict], bins: int = 5) -> tuple[float | None, list[dict]]:
    answered = [r for r in scored if not r["abstain"]]
    if not answered:
        return None, []
    details, ece = [], 0.0
    for i in range(bins):
        low, high = i / bins, (i + 1) / bins
        members = [r for r in answered if low <= r["confidence"] <= high and (i == bins - 1 or r["confidence"] < high)]
        if not members:
            continue
        accuracy = sum(r["correct"] for r in members) / len(members)
        mean_confidence = sum(r["confidence"] for r in members) / len(members)
        ece += len(members) / len(answered) * abs(accuracy - mean_confidence)
        details.append({"low": low, "high": high, "n": len(members), "accuracy": accuracy,
                        "mean_confidence": mean_confidence})
    return ece, details


def evaluate() -> None:
    if not OUTPUT_FILE.exists():
        raise SystemExit(f"No predictions found at {OUTPUT_FILE}")
    predictions = {str(r["market_id"]): r for r in read_jsonl(OUTPUT_FILE)}
    markets = {str(r["market_id"]): r for r in read_jsonl(INPUT_FILE)}
    labels = {str(r["market_id"]): r for r in read_jsonl(LABEL_FILE)}
    scored = []
    for mid, prediction in predictions.items():
        if mid not in markets or mid not in labels:
            continue
        benchmark = labels[mid]["benchmark_outcome"]
        scored.append({
            **prediction,
            "benchmark_outcome": benchmark,
            "correct": (not prediction["abstain"] and prediction["selected_outcome"] == benchmark),
            "topic": markets[mid]["topic_suggested"],
            "task": markets[mid]["resolution_task_suggested"],
        })
    answered = [r for r in scored if not r["abstain"]]
    correct = sum(r["correct"] for r in scored)
    ece, calibration_bins = expected_calibration_error(scored)

    def group_metrics(field: str) -> dict:
        result = {}
        for value in sorted({r[field] for r in scored}):
            members = [r for r in scored if r[field] == value]
            covered = [r for r in members if not r["abstain"]]
            result[value] = {
                "n": len(members),
                "coverage": len(covered) / len(members),
                "overall_accuracy": sum(r["correct"] for r in members) / len(members),
                "selective_accuracy": (sum(r["correct"] for r in covered) / len(covered)) if covered else None,
            }
        return result

    no_markets = [r for r in scored if r["benchmark_outcome"] == "No"]
    predicted_no = [r for r in answered if r["selected_outcome"] == "No"]
    metrics = {
        "model": next(iter(predictions.values())).get("model") if predictions else None,
        "pilot_size": len(markets),
        "predictions_scored": len(scored),
        "coverage": len(answered) / len(scored) if scored else None,
        "abstention_rate": 1 - len(answered) / len(scored) if scored else None,
        "overall_accuracy_abstentions_incorrect": correct / len(scored) if scored else None,
        "selective_accuracy_answered_only": correct / len(answered) if answered else None,
        "mean_confidence_answered": (sum(r["confidence"] for r in answered) / len(answered)) if answered else None,
        "mean_confidence_abstained": (
            sum(r["confidence"] for r in scored if r["abstain"]) / sum(r["abstain"] for r in scored)
            if any(r["abstain"] for r in scored) else None
        ),
        "expected_calibration_error_5_bins_answered": ece,
        "calibration_bins": calibration_bins,
        "benchmark_no_markets": len(no_markets),
        "benchmark_no_overall_accuracy": (sum(r["correct"] for r in no_markets) / len(no_markets)) if no_markets else None,
        "predicted_no_count": len(predicted_no),
        "predicted_no_precision": (sum(r["correct"] for r in predicted_no) / len(predicted_no)) if predicted_no else None,
        "by_topic": group_metrics("topic"),
        "by_task": group_metrics("task"),
        "prediction_distribution": dict(collections.Counter(
            "ABSTAIN" if r["abstain"] else r["selected_outcome"] for r in scored)),
        "benchmark_distribution": dict(collections.Counter(r["benchmark_outcome"] for r in scored)),
    }
    REPORT_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_jsonl(BASELINE / "scored_predictions_DO_NOT_SEND_TO_MODEL.jsonl", scored)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def smoke_test() -> None:
    prepare()
    markets = read_jsonl(INPUT_FILE)
    assert len(markets) == 50
    prompt = json.loads(build_prompt(markets[0]))
    assert set(prompt) == {"question", "rules", "outcomes", "close_time"}
    assert "market_id" not in prompt and "benchmark_outcome" not in prompt
    validate_result({
        "selected_outcome": "", "confidence": 0.2, "abstain": True,
        "knowledge_basis": "insufficient_information",
        "negative_resolution_basis": "insufficient_information",
        "rule_interpretation": "test", "reason": "test",
    }, markets[0]["outcomes"])
    print("Smoke test passed: 50 inputs, labels isolated, prompt allowlist enforced.")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("smoke-test")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--model")
    run_parser.add_argument("--limit", type=int)
    run_parser.add_argument("--max-attempts", type=int, default=3)
    sub.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "prepare": prepare()
    elif args.command == "smoke-test": smoke_test()
    elif args.command == "run": run(args.model, args.limit, args.max_attempts)
    elif args.command == "evaluate": evaluate()


if __name__ == "__main__":
    main()
