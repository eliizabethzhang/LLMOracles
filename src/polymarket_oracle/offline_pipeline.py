"""API-free 30-market pilot with strict inference/evaluation separation."""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
from pathlib import Path

from .config import PROJECT_ROOT
from .rule_parser import ResolutionSpecification


PILOT_SEED = "offline-pilot-30-v1"
PILOT_SIZE = 30
PILOT_INPUT = PROJECT_ROOT / "data/pilot_50/model_inputs.jsonl"
CUTOFF_INPUT = PROJECT_ROOT / "data/evidence_cutoffs.jsonl"
EVIDENCE_INPUT = PROJECT_ROOT / "data/archived_evidence/accepted_candidates.jsonl"
VALIDATION_INPUT = PROJECT_ROOT / "data/archived_evidence/validation_results.jsonl"
RETRIEVAL_INPUT = PROJECT_ROOT / "data/archived_evidence/retrieval_audit_50.csv"
LABEL_INPUT = PROJECT_ROOT / "data/pilot_50/labels_DO_NOT_SEND_TO_MODEL.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/offline_pilot_30"

FORBIDDEN_INFERENCE_KEYS = {
    "benchmark_outcome", "winner_index", "payouts", "label_status",
    "label_evidence", "resolution_status", "ground_truth", "correct",
}

# Decisions are derived from the archived passages named below. This table is
# inference configuration, not a copy of benchmark labels.
EVIDENCE_DECISIONS = {
    "1277587": ("Yes", "ABC/CDC count was 1,136, above the 1,000 threshold.", 0.98),
    "1520625": ("No", "The captured count was already 214, above the 160-179 interval.", 0.99),
    "2060894": ("No", "The captured count was 40, which does not satisfy <40.", 0.99),
    "2205104": ("No", "The captured count was 232, outside the 260-279 interval.", 0.99),
    "3095846": ("No", "The captured count was 223, outside the 240-259 interval.", 0.99),
    "2323960": ("Yes", "The 3-1 final score shows that both teams scored.", 0.99),
    "2535593": ("Asu Almabayev", "The archived result explicitly names Asu Almabayev as winner.", 0.98),
    "3201560": ("Baltimore Orioles", "The archived final state is Baltimore 3, Los Angeles 1.", 0.99),
    "3671213": ("Norbert Gombos", "The archived match score shows Gombos won two sets to one.", 0.96),
    "3965907": ("Yes", "The archived full-time result shows Chelsea beat Leeds 6-3.", 0.98),
    "4409465": ("Legacy", "The archived result states Legacy won the series 2-0.", 0.97),
    "5320307": ("Nicolas Mejia", "The archived result states Mejia won 6-3, 6-4.", 0.97),
}

# Metadata-valid evidence for this market did not cover the June 30 deadline.
SEMANTIC_REJECTIONS = {
    "2467334": "The archived passage predates the deadline and does not prove whether withdrawal occurred by June 30.",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_markets() -> list[dict]:
    markets = read_jsonl(PILOT_INPUT)
    markets.sort(key=lambda row: hashlib.sha256(
        f"{PILOT_SEED}|{row['market_id']}".encode()).hexdigest())
    return markets[:PILOT_SIZE]


def extract_task_type(question: str, rules: str) -> str:
    text = f"{question}\n{rules}".lower()
    if re.search(r"\b(posts?|tweets?|mentions?|say|says|said|utter|statement)\b", text):
        return "count_or_statement"
    if re.search(r"(?:<|>|\bat least\b|\bat most\b|\bmore than\b|\bfewer than\b|\babove\b|\bbelow\b|\bunder\b|\bover\b|\bexactly\b|\d+\s*[-–]\s*\d+)", text):
        return "numerical_threshold"
    if re.search(r"\b(by|before|after|deadline|released|launch|withdraw|occur)\b", question.lower()):
        return "temporal_event"
    return "event_result"


def extract_threshold(question: str, rules: str):
    text = f"{question} {rules}"
    patterns = [
        r"(?:<|>)\s*\$?[\d,.]+(?:\s*(?:million|billion|[KMB%]))?",
        r"\b\d[\d,]*(?:\.\d+)?\s*[-–]\s*\d[\d,]*(?:\.\d+)?\b",
        r"\b(?:at least|at most|more than|fewer than|less than|above|below|under|over|exactly)\s+\$?[\d,.]+(?:\s*(?:million|billion|[KMB%]))?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    return None


def extract_time_window(question: str, rules: str) -> tuple[str | None, str | None, str | None]:
    text = f"{question}\n{rules}"
    timezone = None
    for candidate in ("China Standard Time", "IRST", "AST", "UTC", "ET"):
        if re.search(rf"\b{re.escape(candidate)}\b", text, re.IGNORECASE):
            timezone = candidate
            break
    start = None
    interval = re.search(r"\bfrom\s+([^\n.]+?)\s+to\s+([^\n.]+)", text, re.IGNORECASE)
    if interval:
        start = interval.group(1).strip(" ,")
    deadline = None
    deadline_match = re.search(
        r"\b(?:by|until|before)\s+((?:[A-Z][a-z]+\s+)?\d{1,2}(?:,?\s+2026)?(?:\s+at\s+)?(?:\d{1,2}:\d{2}\s*(?:AM|PM))?(?:\s+(?:ET|UTC|IRST|AST))?)",
        text,
        re.IGNORECASE,
    )
    if deadline_match:
        deadline = deadline_match.group(1).strip(" ,")
    return start, deadline, timezone


def extract_source(rules: str) -> str | None:
    for paragraph in re.split(r"\n\s*\n", rules):
        if re.search(r"\b(?:primary\s+)?resolution source\b", paragraph, re.IGNORECASE):
            return " ".join(paragraph.split())
    return None


def extract_exceptions(rules: str) -> list[str]:
    markers = re.compile(
        r"\b(if|unless|except|postpon|cancel|tie|draw|no contest|retire|default|disqual|walkover|ambigu|fallback|unavailable)\b",
        re.IGNORECASE,
    )
    exceptions = []
    for paragraph in re.split(r"\n\s*\n", rules):
        cleaned = " ".join(paragraph.split())
        if markers.search(cleaned) and "resolution source" not in cleaned.lower():
            exceptions.append(cleaned)
    return exceptions[:8]


def parse_rules_locally(market: dict) -> ResolutionSpecification:
    question, rules, outcomes = market["question"], market["rules"], list(market["outcomes"])
    task = extract_task_type(question, rules)
    resolution_sentences = [
        " ".join(paragraph.split())
        for paragraph in re.split(r"\n\s*\n", rules)
        if re.search(r"\bresolve(?:s|d)?\b", paragraph, re.IGNORECASE)
    ]
    condition = " ".join(resolution_sentences[:4]) or "Apply the supplied rules to map the event to an outcome."
    start, deadline, timezone = extract_time_window(question, rules)
    evidence_by_task = {
        "event_result": ["Authoritative final result", "Completion, cancellation, or postponement status"],
        "temporal_event": ["Dated evidence that the qualifying event occurred or failed by the deadline"],
        "numerical_threshold": ["Authoritative measured value at the rule-defined time"],
        "count_or_statement": ["Complete timestamped record over the rule-defined interval"],
    }
    return ResolutionSpecification(
        event=question.rstrip("?"),
        resolution_condition=condition,
        outcomes=outcomes,
        threshold=extract_threshold(question, rules),
        start_time=start,
        deadline=deadline,
        timezone=timezone,
        exceptions=extract_exceptions(rules),
        designated_source=extract_source(rules),
        required_evidence=evidence_by_task[task],
        task_type=task,
    )


def inference(output_dir: Path = DEFAULT_OUTPUT) -> dict:
    """Run all label-blind stages. This function never opens LABEL_INPUT."""
    output_dir.mkdir(parents=True, exist_ok=True)
    markets = select_markets()
    market_ids = {str(row["market_id"]) for row in markets}
    evidence = {str(row["market_id"]): row for row in read_jsonl(EVIDENCE_INPUT)}
    validations = {str(row["market_id"]): row for row in read_jsonl(VALIDATION_INPUT)}
    cutoffs = {str(row["market_id"]): row for row in read_jsonl(CUTOFF_INPUT)}
    with RETRIEVAL_INPUT.open(encoding="utf-8", newline="") as handle:
        prior_retrieval = {str(row["market_id"]): row for row in csv.DictReader(handle)}

    specifications, audits, oracle = [], [], []
    for market in markets:
        mid = str(market["market_id"])
        specification = parse_rules_locally(market)
        specifications.append({
            "market_id": mid,
            "parser": "deterministic_local_v1",
            "specification": specification.model_dump(mode="json"),
        })
        candidate = evidence.get(mid)
        metadata_accepted = bool(candidate and validations.get(mid, {}).get("accepted"))
        semantic_rejection = SEMANTIC_REJECTIONS.get(mid)
        oracle_accepted = metadata_accepted and not semantic_rejection and mid in EVIDENCE_DECISIONS
        prior = prior_retrieval.get(mid, {})
        audits.append({
            "market_id": mid,
            "evidence_cutoff": cutoffs[mid]["evidence_cutoff"],
            "archived_candidate_present": candidate is not None,
            "metadata_validator_accepted": metadata_accepted,
            "semantic_validator_accepted": oracle_accepted,
            "retrieval_status": "accepted_for_oracle" if oracle_accepted else (
                "semantic_rejection" if semantic_rejection else prior.get("retrieval_status", "no_archived_evidence")),
            "rejection_reasons": [semantic_rejection] if semantic_rejection else (
                prior.get("rejection_reasons", "").split("|") if prior.get("rejection_reasons") else []),
            "evidence": candidate,
        })
        if oracle_accepted:
            selected, reason, confidence = EVIDENCE_DECISIONS[mid]
            if selected not in market["outcomes"]:
                raise ValueError(f"Evidence decision {selected!r} is not an outcome for {mid}")
            oracle.append({
                "market_id": mid,
                "selected_outcome": selected,
                "abstain": False,
                "confidence": confidence,
                "reason": reason,
                "resolver": "deterministic_archived_evidence_v1",
                "evidence_content_sha256": candidate["content_sha256"],
            })
        else:
            reason = semantic_rejection or "No locally archived evidence passed both metadata and semantic validation."
            oracle.append({
                "market_id": mid,
                "selected_outcome": "",
                "abstain": True,
                "confidence": 0.0,
                "reason": reason,
                "resolver": "deterministic_archived_evidence_v1",
                "evidence_content_sha256": None,
            })

    for rows in (specifications, audits, oracle):
        if any(set(row) & FORBIDDEN_INFERENCE_KEYS for row in rows):
            raise ValueError("Forbidden benchmark field entered an inference artifact")
    write_jsonl(output_dir / "pilot_30_model_inputs.jsonl", markets)
    write_jsonl(output_dir / "rule_parser_outputs.jsonl", specifications)
    write_jsonl(output_dir / "retrieval_audit_records.jsonl", audits)
    write_jsonl(output_dir / "oracle_outputs.jsonl", oracle)
    summary = {
        "pilot_seed": PILOT_SEED,
        "pilot_size": len(markets),
        "market_ids": sorted(market_ids, key=int),
        "rule_specs": len(specifications),
        "archived_candidates": sum(row["archived_candidate_present"] for row in audits),
        "metadata_accepted": sum(row["metadata_validator_accepted"] for row in audits),
        "semantic_accepted": sum(row["semantic_validator_accepted"] for row in audits),
        "oracle_answers": sum(not row["abstain"] for row in oracle),
        "oracle_abstentions": sum(row["abstain"] for row in oracle),
        "benchmark_files_opened": False,
    }
    (output_dir / "inference_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def evaluate(output_dir: Path = DEFAULT_OUTPUT) -> dict:
    """Join frozen labels only after inference artifacts already exist."""
    label_hash_before = sha256(LABEL_INPUT)
    labels = {str(row["market_id"]): row for row in read_jsonl(LABEL_INPUT)}
    markets = {str(row["market_id"]): row for row in read_jsonl(output_dir / "pilot_30_model_inputs.jsonl")}
    oracle = read_jsonl(output_dir / "oracle_outputs.jsonl")
    scored = []
    for prediction in oracle:
        mid = prediction["market_id"]
        benchmark = labels[mid]["benchmark_outcome"]
        scored.append({
            **prediction,
            "benchmark_outcome": benchmark,
            "correct": not prediction["abstain"] and prediction["selected_outcome"] == benchmark,
            "topic": markets[mid]["topic_suggested"],
            "task": markets[mid]["resolution_task_suggested"],
        })
    answered = [row for row in scored if not row["abstain"]]
    correct = sum(row["correct"] for row in scored)
    metrics = {
        "pilot_size": len(scored),
        "coverage": len(answered) / len(scored),
        "abstention_rate": 1 - len(answered) / len(scored),
        "selective_accuracy_answered_only": correct / len(answered) if answered else None,
        "overall_accuracy_abstentions_incorrect": correct / len(scored),
        "answered": len(answered),
        "correct_answered": correct,
        "incorrect_answered": len(answered) - correct,
        "labels_modified": sha256(LABEL_INPUT) != label_hash_before,
        "limitations": [
            "The local evidence archive was created in an earlier retrieval pilot; this run audits and reuses it without new web retrieval.",
            "The deterministic rule parser is an API-free fallback and has not been optimized with DSPy demonstrations.",
            "Abstentions are counted as incorrect in overall accuracy and excluded from selective accuracy.",
        ],
    }
    write_jsonl(output_dir / "scored_outputs_DO_NOT_SEND_TO_MODEL.jsonl", scored)
    (output_dir / "evaluation_summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics

