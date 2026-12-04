#!/usr/bin/env python3
"""Run the API-free 30-market pipeline and then evaluate it."""

import json

from polymarket_oracle.offline_pipeline import DEFAULT_OUTPUT, evaluate, inference


def main() -> None:
    inference_summary = inference(DEFAULT_OUTPUT)
    evaluation_summary = evaluate(DEFAULT_OUTPUT)
    print(json.dumps({
        "inference": inference_summary,
        "evaluation": evaluation_summary,
        "output_directory": str(DEFAULT_OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()

