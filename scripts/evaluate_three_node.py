#!/usr/bin/env python3
"""Evaluate three-node oracle predictions against ground truth."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def expected_calibration_error(scored: list[dict], bins: int = 5) -> tuple[float | None, list[dict]]:
    answered = [r for r in scored if not r.get("abstained", False)]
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


def group_metrics(scored: list[dict], field: str) -> dict:
    result = {}
    for value in sorted({r[field] for r in scored}):
        members = [r for r in scored if r[field] == value]
        covered = [r for r in members if not r.get("abstained", False)]
        result[value] = {
            "n": len(members),
            "coverage": len(covered) / len(members) if members else 0,
            "overall_accuracy": sum(r["correct"] for r in members) / len(members) if members else 0,
            "selective_accuracy": (sum(r["correct"] for r in covered) / len(covered)) if covered else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate three-node oracle predictions")
    parser.add_argument("--split", choices=["train", "development", "test", "pilot_50"], default="development")
    parser.add_argument("--predictions", type=Path, help="Predictions JSONL file")
    parser.add_argument("--labels", type=Path, help="Benchmark labels JSONL file")
    parser.add_argument("--input", type=Path, help="Model inputs JSONL file")
    args = parser.parse_args()

    from polymarket_oracle.config import PROJECT_ROOT

    # Default paths
    if args.split == "pilot_50":
        pred_path = args.predictions or PROJECT_ROOT / f"outputs/three_node_{args.split}.jsonl"
        label_path = args.labels or PROJECT_ROOT / f"data/pilot_50/labels_DO_NOT_SEND_TO_MODEL.jsonl"
        input_path = args.input or PROJECT_ROOT / f"data/pilot_50/model_inputs.jsonl"
    else:
        pred_path = args.predictions or PROJECT_ROOT / f"outputs/three_node_{args.split}.jsonl"
        label_path = args.labels or PROJECT_ROOT / f"data/benchmarks/{args.split}_labels_DO_NOT_SEND_TO_MODEL.jsonl"
        input_path = args.input or PROJECT_ROOT / f"data/model_inputs/{args.split}.jsonl"

    if not pred_path.exists():
        print(f"Error: Predictions file not found: {pred_path}")
        sys.exit(1)
    if not label_path.exists():
        print(f"Error: Labels file not found: {label_path}")
        sys.exit(1)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    # Load data
    predictions = {str(r["market_id"]): r for r in read_jsonl(pred_path)}
    labels = {str(r["market_id"]): r for r in read_jsonl(label_path)}
    markets = {str(r["market_id"]): r for r in read_jsonl(input_path)}

    # Score predictions
    scored = []
    for mid, pred in predictions.items():
        if mid not in labels or mid not in markets:
            continue

        benchmark = labels[mid].get("benchmark_outcome")
        if benchmark is None:
            continue

        # Get aggregated outcome
        agg = pred.get("aggregated", {})
        final_outcome = agg.get("final_outcome", "")
        confidence = agg.get("confidence", 0.0)

        # Check if abstained (empty outcome or low confidence)
        abstained = final_outcome == "" or confidence < 0.5

        scored.append({
            **pred,
            "benchmark_outcome": benchmark,
            "correct": (not abstained and final_outcome == benchmark),
            "abstained": abstained,
            "confidence": confidence,
            "topic": markets[mid].get("topic_suggested", "unknown"),
            "task": markets[mid].get("resolution_task_suggested", "unknown"),
        })

    if not scored:
        print("No predictions scored.")
        return

    answered = [r for r in scored if not r["abstained"]]
    correct = sum(r["correct"] for r in scored)
    ece, calibration_bins = expected_calibration_error(scored)

    metrics = {
        "split": args.split,
        "total_markets": len(scored),
        "predictions_scored": len(scored),
        "coverage": len(answered) / len(scored) if scored else 0,
        "abstention_rate": 1 - len(answered) / len(scored) if scored else 0,
        "overall_accuracy": correct / len(scored) if scored else 0,
        "selective_accuracy": sum(r["correct"] for r in answered) / len(answered) if answered else 0,
        "mean_confidence": sum(r["confidence"] for r in answered) / len(answered) if answered else 0,
        "expected_calibration_error": ece,
        "calibration_bins": calibration_bins,
        "benchmark_distribution": dict(collections.Counter(r["benchmark_outcome"] for r in scored)),
        "prediction_distribution": dict(collections.Counter(
            "ABSTAIN" if r["abstained"] else r["aggregated"].get("final_outcome", "") for r in scored
        )),
        "by_topic": group_metrics(scored, "topic"),
        "by_task": group_metrics(scored, "task"),
    }

    # Per-node accuracy
    for channel in ["news", "social", "documents"]:
        node_correct = 0
        node_answered = 0
        for r in scored:
            node_res = r.get("node_resolutions", {}).get(channel, {})
            outcome = node_res.get("selected_outcome", "")
            conf = node_res.get("confidence", 0.0)
            node_abstained = outcome == "" or conf < 0.5
            if not node_abstained:
                node_answered += 1
                if outcome == r["benchmark_outcome"]:
                    node_correct += 1

        metrics[f"{channel}_accuracy"] = node_correct / len(scored) if scored else 0
        metrics[f"{channel}_selective_accuracy"] = node_correct / node_answered if node_answered else 0
        metrics[f"{channel}_coverage"] = node_answered / len(scored) if scored else 0

    # Disagreement vs error analysis
    disagreements = [r["aggregated"].get("disagreement_score", 0) for r in scored]
    errors = [r for r in scored if not r["correct"]]
    correct_preds = [r for r in scored if r["correct"]]

    if disagreements:
        metrics["mean_disagreement"] = sum(disagreements) / len(disagreements)
        metrics["disagreement_errors"] = sum(r["aggregated"].get("disagreement_score", 0) for r in errors) / len(errors) if errors else 0
        metrics["disagreement_correct"] = sum(r["aggregated"].get("disagreement_score", 0) for r in correct_preds) / len(correct_preds) if correct_preds else 0

    # Grounding vs accuracy (if available)
    # This would need grounding scores in predictions

    # Print results
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()