import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as handle:
        return {str(json.loads(line)["market_id"]) for line in handle if line.strip()}


def test_split_counts_and_label_alignment():
    expected = {"train": 2800, "development": 600, "test": 600}
    split_ids = {}
    for split, count in expected.items():
        model_ids = ids(ROOT / f"data/model_inputs/{split}.jsonl")
        label_ids = ids(ROOT / f"data/benchmarks/{split}_labels_DO_NOT_SEND_TO_MODEL.jsonl")
        assert len(model_ids) == count
        assert model_ids == label_ids
        split_ids[split] = model_ids
    assert not (split_ids["train"] & split_ids["development"])
    assert not (split_ids["train"] & split_ids["test"])
    assert not (split_ids["development"] & split_ids["test"])


def test_benchmark_fields_absent_from_model_inputs():
    forbidden = {
        "benchmark_outcome", "winner_index", "payouts", "label_status",
        "label_evidence", "resolution_status", "resolved_at",
    }
    for split in ("train", "development", "test"):
        with (ROOT / f"data/model_inputs/{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                assert not (set(json.loads(line)) & forbidden)


def test_pilot_is_training_only():
    pilot = ids(ROOT / "data/pilot_50/model_inputs.jsonl")
    assert len(pilot) == 50
    assert pilot <= ids(ROOT / "data/model_inputs/train.jsonl")
    assert not (pilot & ids(ROOT / "data/model_inputs/development.jsonl"))
    assert not (pilot & ids(ROOT / "data/model_inputs/test.jsonl"))

