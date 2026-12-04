import json

from polymarket_oracle.offline_pipeline import (
    FORBIDDEN_INFERENCE_KEYS,
    PILOT_SIZE,
    evaluate,
    inference,
    parse_rules_locally,
    select_markets,
)


def test_local_parser_preserves_outcomes():
    market = select_markets()[0]
    specification = parse_rules_locally(market)
    assert specification.outcomes == market["outcomes"]
    assert specification.event
    assert specification.resolution_condition


def test_offline_pipeline_is_label_blind_and_complete(tmp_path):
    summary = inference(tmp_path)
    assert summary["pilot_size"] == PILOT_SIZE
    assert summary["benchmark_files_opened"] is False
    for filename in ("rule_parser_outputs.jsonl", "retrieval_audit_records.jsonl", "oracle_outputs.jsonl"):
        rows = [json.loads(line) for line in (tmp_path / filename).open()]
        assert len(rows) == PILOT_SIZE
        assert all(not (set(row) & FORBIDDEN_INFERENCE_KEYS) for row in rows)
    metrics = evaluate(tmp_path)
    assert metrics["pilot_size"] == PILOT_SIZE
    assert metrics["labels_modified"] is False

