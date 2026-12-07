"""
evidence_grounded_oracle.py

Single evidence-grounded oracle built around the existing RuleParser:

RuleParser
    -> QueryGenerator
    -> Controlled Retrieval
    -> EvidenceExtractor
    -> Resolver
    -> CitationVerifier

Expected rule_parser.py interface:

    parser = RuleParser()
    prediction = parser(
        question=...,
        rules=...,
        outcomes=...,
    )
    specification = prediction.specification

where specification is a validated ResolutionSpecification Pydantic model.

Final resolution schema:

{
  "outcome": "",
  "confidence": 0.0,
  "evidence_sufficient": false,
  "supporting_source_ids": [],
  "contradicting_source_ids": [],
  "temporal_conditions_satisfied": false,
  "abstain_reason": null
}

The full returned record also stores:
- parsed rule specification
- generated queries
- retrieved passages
- extracted evidence
- rationale claims
- citation audit

This preserves an auditable evidence trail while keeping the final resolution
object exactly in the requested format.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from hashlib import sha256
from urllib.parse import urlparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

import dspy
from pydantic import BaseModel, ConfigDict, Field, field_validator

from polymarket_oracle.rule_parser import RuleParser, ResolutionSpecification
from polymarket_oracle.config import get_configured_lm, env_flag
from polymarket_oracle.stage_cache import StageCache, module_fingerprint, digest

from dateutil import parser as dtparser


def _log_stage(market_id, stage, started, prediction):
    try:
        usage = prediction.get_lm_usage() or {}
        prompt = sum(v.get("prompt_tokens", 0) or 0 for v in usage.values())
        completion = sum(v.get("completion_tokens", 0) or 0 for v in usage.values())
        counts = f" prompt={prompt} completion={completion}" if usage else ""
    except Exception:
        counts = ""
    print(f"[{market_id}] {stage}: {time.monotonic() - started:.1f}s{counts}", flush=True)


def _to_date(value):
    if not value:
        return None
    try:
        return dtparser.parse(value, fuzzy=True).date()
    except (ValueError, OverflowError):
        return None

def _event_date_matches(event_date, specification, tolerance_days: int = 1):
    """True/False if comparable, None if the passage states no usable date."""
    target = _spec_target_date(specification)
    if target is None:
        return True  # nothing to compare against
    day = _to_date(event_date)
    if day is None:
        return None
    return abs((day - target).days) <= tolerance_days


def _event_temporal_matches(event_date, specification):
    """Check an extracted event date against a point date or rule window."""
    day = _to_date(event_date)
    if day is None:
        return None

    start = _to_date(specification.start_time)
    deadline = _to_date(specification.deadline)
    if start is not None and deadline is not None:
        if deadline < start:
            start, deadline = deadline, start
        return start <= day <= deadline
    return _event_date_matches(event_date, specification)

def _date_patterns(day) -> list[re.Pattern]:
    forms = {
        f"{day.strftime('%B')} {day.day}", f"{day.day} {day.strftime('%B')}",
        f"{day.strftime('%b')} {day.day}", f"{day.day} {day.strftime('%b')}",
        day.isoformat(), day.strftime("%m/%d/%Y"),
        day.strftime("%d/%m/%Y"), day.strftime("%d.%m.%Y"),
    }
    return [
        re.compile(rf"\b{re.escape(f.lower())}(?:st|nd|rd|th)?\b")
        for f in forms
    ]


def _mentions_date(text: str, patterns: list[re.Pattern]) -> bool:
    low = text.lower()
    return any(pat.search(low) for pat in patterns)


_NUMBER_TOKEN = re.compile(r"(?<![a-z])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![a-z])", re.I)


def _number_tokens(text: str) -> set[str]:
    return {m.group(0).replace(",", "").casefold() for m in _NUMBER_TOKEN.finditer(text or "")}


def _claim_numbers_grounded(claim: str | None, passage_text: str) -> bool:
    """A factual claim may not introduce numeric values absent from its passage."""
    return _number_tokens(claim or "") <= _number_tokens(passage_text or "")


def _mentions_exact_year_date(text: str, day) -> bool:
    if day is None:
        return True
    forms = (
        day.isoformat(), f"{day:%B} {day.day}, {day.year}",
        f"{day:%b} {day.day}, {day.year}",
        f"{day.day} {day:%B} {day.year}", f"{day.day} {day:%b} {day.year}",
    )
    low = (text or "").casefold()
    return any(re.search(rf"(?<!\w){re.escape(form.casefold())}(?!\w)", low) for form in forms)


_EVENT_PAIR = re.compile(r"(.{2,80}?)\s*(?:vs?\.?|versus|at|[-–—])\s*(.{2,80}?)(?:\s+(?:on|in|during)\s+|$)", re.I)


def _event_participant_terms(specification) -> list[list[str]]:
    match = _EVENT_PAIR.search(specification.event or "")
    if not match:
        return []
    stop = {"the", "match", "game", "final", "result", "winner", "on", "in", "at", "for", "team", "men", "women", "mens", "womens", "singles", "doubles", "fc", "cf", "club"}
    parts = []
    for side in match.groups():
        words = [w.casefold() for w in re.findall(r"[A-Za-z][A-Za-z.'’-]*", side)]
        words = [w for w in words if len(w) > 2 and w not in stop]
        words = [w.strip(".'’") for w in words]
        if words:
            parts.append(words)
    return parts if len(parts) == 2 else []


def _market_event_day(market):
    """Get a calendar day from structured market metadata, if available."""
    slug = str(market.get("event_slug") or "")
    match = re.search(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)", slug)
    day = _to_date(match.group(1)) if match else None
    if day:
        return day
    return _to_date(str(market.get("scheduled_end_at") or "")[:10])


# ---------------------------------------------------------------------
# Deterministic helpers (no LLM): target date, passage cleaning, result shape
# ---------------------------------------------------------------------

_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _spec_target_date(specification):
    """The event date the evidence must match.

    start_time / deadline when the parser filled them; otherwise an ISO date
    written in the event or resolution condition. The parser often leaves
    start_time null even though the event string reads "... match on
    2026-02-18", which silently disabled every date check.
    """
    for value in (specification.start_time, specification.deadline):
        day = _to_date(value)
        if day:
            return day
    for text in (specification.event, specification.resolution_condition):
        match = _ISO_DATE.search(text or "")
        if match:
            day = _to_date(match.group(0))
            if day:
                return day
    return None


def _apply_market_metadata(specification, market) -> None:
    """Apply structured source metadata and anchor yearless dates.

    Recurring markets often say "February 10-16" without a year. The parser
    is instructed not to guess, but local models sometimes emit a stale year
    anyway. The market's scheduled_end_at provides a deterministic year anchor
    when the parsed boundary is within 31 days of that scheduled date. A
    full, coherent date in the market text wins; a short year inferred by the
    model may be corrected from the event slug/schedule. A structured
    resolution_source is canonical over free-form parser output.
    """
    raw = f"{market.get('question', '')}\n{market.get('rules', '')}"
    # Structured market metadata is authoritative. A parser may return a
    # broad textual source such as "the company or its CEO"; retaining that
    # string would prevent the retriever from recognizing the canonical
    # official domain supplied by the dataset.
    market_source = market.get("resolution_source")
    if market_source:
        specification.designated_source = str(market_source)

    # Discard malformed machine-looking timestamps (e.g. T90:00:00); they
    # cannot safely be passed to retrieval or treated as temporal constraints.
    for field in ("start_time", "deadline"):
        value = getattr(specification, field, None)
        if value and re.match(r"^\d{4}-\d{2}-\d{2}T", value):
            try:
                dtparser.isoparse(value)
            except (ValueError, OverflowError, TypeError):
                setattr(specification, field, None)

    scheduled = _market_event_day(market)
    if scheduled is None:
        return

    # Event slugs/schedules repair stale years emitted by the parser (for
    # example 1926 when the rules say "20 Feb '26"). Only anchor when the
    # market text has the same month/day, or has no date at all.
    target = _spec_target_date(specification)
    raw_day_match = re.search(
        r"\b(?:([A-Za-z]+)\s+(\d{1,2})|(\d{1,2})\s+([A-Za-z]+))\b", raw
    )
    month_day_in_market = False
    if raw_day_match:
        month_name = raw_day_match.group(1) or raw_day_match.group(4)
        day_num = int(raw_day_match.group(2) or raw_day_match.group(3))
        try:
            month_num = dtparser.parse(month_name).month
            month_day_in_market = (month_num, day_num) == (scheduled.month, scheduled.day)
        except (ValueError, OverflowError):
            pass
    if target and target != scheduled and not month_day_in_market:
        # Keep an explicit, coherent market date over a generic scheduled end.
        return

    for field in ("start_time", "deadline"):
        value = getattr(specification, field, None)
        parsed = _to_date(value)
        if parsed is None:
            continue
        try:
            anchored_date = parsed.replace(year=scheduled.year)
        except ValueError:
            continue
        if abs((anchored_date - scheduled).days) > 31:
            continue
        # Retain the time and timezone representation while replacing only
        # the model-guessed year. Date-only values stay date-only.
        corrected = re.sub(r"^\d{4}", str(scheduled.year), value)
        setattr(specification, field, corrected)

    if specification.task_type in ("event_result", "numerical_threshold") and target is None:
        specification.start_time = scheduled.isoformat()
        if specification.task_type == "event_result":
            specification.deadline = scheduled.isoformat()
    elif target and specification.task_type in ("event_result", "numerical_threshold"):
        if specification.start_time is None:
            specification.start_time = target.isoformat()
        if specification.task_type == "event_result" and specification.deadline is None:
            specification.deadline = target.isoformat()
    elif (
        target and month_day_in_market and target != scheduled
        and (
            not re.findall(r"\b20\d{2}\b", raw)
            or str(scheduled.year) in re.findall(r"\b20\d{2}\b", raw)
        )
        and specification.task_type in ("event_result", "numerical_threshold")
    ):
        # Correct a model-guessed year when the raw market date is yearless
        # or uses a short year that produced an invalid century.
        for field in ("start_time", "deadline"):
            value = getattr(specification, field, None)
            if value and _to_date(value) == target:
                setattr(specification, field, re.sub(r"^\d{4}", str(scheduled.year), value))
        if _spec_target_date(specification) != scheduled:
            specification.start_time = scheduled.isoformat()
            if specification.task_type == "event_result":
                specification.deadline = scheduled.isoformat()
            for field in ("event", "resolution_condition"):
                value = getattr(specification, field, "") or ""
                setattr(specification, field, re.sub(r"\b\d{4}-\d{2}-\d{2}\b", scheduled.isoformat(), value))


# Lines that are page furniture, not evidence. They cost tokens and distract
# small models (an ESPN passage was ~60% gambling disclaimer).
_BOILERPLATE_LINE = re.compile(
    r"gambling problem|gamblinghelp|\b1-800-|\bterms:|draftkings|sportsbook|"
    r"eligibility restrictions|void in |copyright|\u00a9|all rights reserved|"
    r"cookie|privacy policy|subscribe|sign (?:in|up)|log ?in\b|"
    r"skip to (?:main )?content|enable javascript|ad ?block|"
    r"^watch\b|^advertisement$",
    re.I,
)


def _clean_passage_text(text: str, max_chars: int = 1500) -> str:
    """Drop boilerplate lines and duplicates. The STORED passage is unchanged;
    only the text sent to the model is cleaned."""
    kept: list[str] = []
    seen: set[str] = set()
    for line in (text or "").splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 3 or _BOILERPLATE_LINE.search(line):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(line)
    cleaned = "\n".join(kept)[:max_chars].rstrip()
    return cleaned or (text or "")[:max_chars]


# "3-1", "83-72", "2 - 0" as a standalone score; not part of a date or phone.
_SCORE_RE = re.compile(r"(?<![\d.\-])\d{1,3}\s*[-\u2013]\s*\d{1,3}(?![\d.\-])")

_GENERIC_EVENT_TERMS = {
    "the", "and", "vs", "versus", "will", "win", "wins", "won", "match",
    "game", "result", "results", "between", "final", "score", "for", "with",
    "from", "over", "against",
}


def _looks_like_result(
    title: str | None,
    text: str,
    specification,
    *,
    min_coverage: float = 0.5,
) -> bool:
    """Cheap, high-precision test: does this passage look like a result page
    for THIS event? Used only to FAST-ACCEPT past the LLM relevance gate, so
    a false positive costs one extra extraction and a false negative falls
    through to the normal gate. It never rejects anything.

    All must hold: event_result task, a standalone score, at least
    `min_coverage` of the event's distinctive name terms (5-letter prefixes,
    so Milan/Milano and Inter/Internazionale match), and, when the event date
    is known, a mention of that date.
    """
    if specification.task_type != "event_result":
        return False

    blob = f"{title or ''}\n{text}"
    if not _SCORE_RE.search(blob):
        return False

    terms = {
        t for t in re.findall(r"[a-z]{3,}", (specification.event or "").lower())
        if t not in _GENERIC_EVENT_TERMS
    }
    if not terms:
        return False

    low = blob.lower()
    hits = sum(1 for t in terms if re.search(rf"\b{re.escape(t[:5])}", low))
    if hits / len(terms) < min_coverage:
        return False

    target = _spec_target_date(specification)
    if target is not None and not _mentions_date(blob, _date_patterns(target)):
        return False

    return True


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


def _choice_or(value, choices: tuple[str, ...], fallback: str) -> str:
    """Use a safe label when a local model leaves a categorical field blank."""
    normalized = str(value or "").strip().lower()
    return normalized if normalized in choices else fallback


# =====================================================================
# RETRIEVAL TYPES
# =====================================================================

@dataclass(frozen=True)
class RetrievedPassage:
    """
    One passage from controlled retrieval.

    source_id:
        Stable identifier for the source/document.

    passage_id:
        Stable identifier for this exact stored passage.

    text:
        Text that downstream modules are allowed to reason over and cite.
    """

    source_id: str
    passage_id: str
    text: str
    title: str | None = None
    url: str | None = None
    published_at: str | None = None
    retrieved_at: str | None = None
    source_type: str | None = None
    archive_url: str | None = None


class ControlledRetriever(Protocol):
    """
    Adapter interface for your existing controlled retrieval system.

    Replace this with your current retriever without changing the rest
    of the oracle.
    """

    def retrieve(
        self,
        *,
        query: str,
        designated_source: str | None,
        start_time: str | None,
        deadline: str | None,
        timezone: str | None,
        evidence_cutoff: str | None,
        top_k: int,
    ) -> list[RetrievedPassage]:
        ...


# =====================================================================
# QUERY GENERATOR
# =====================================================================

class GenerateEvidenceQueries(dspy.Signature):
    """Generate targeted evidence queries from a parsed resolution specification.

    Search for the concrete facts needed to apply the market's written rules.

    Do NOT:
    - search for Polymarket's settlement/result page
    - search for a benchmark label
    - ask "how did this market resolve?"
    - use market odds as evidence

    If the rules designate a source, prioritize queries likely to retrieve
    evidence from that source.

    Query the real-world event and the concrete fact needed to apply the
    condition. Preserve names, dates, numeric thresholds, and announcement
    wording. Do not search prediction-market option prices, odds, or market
    pages unless the task itself is a numerical price threshold.

    Generate complementary queries rather than several paraphrases of the
    same query.
    """

    question: str = dspy.InputField(desc="Original market question.")
    specification: ResolutionSpecification = dspy.InputField(
        desc="Validated parsed market-resolution specification."
    )

    queries: list[str] = dspy.OutputField(
        desc="Two to six concrete evidence-retrieval queries."
    )


class QueryGenerator(dspy.Module):
    def __init__(self, use_cot: bool = True) -> None:
        super().__init__()
        predictor = dspy.ChainOfThought if use_cot else dspy.Predict
        self.generate = predictor(GenerateEvidenceQueries)

    def forward(
        self,
        question: str,
        specification: ResolutionSpecification,
    ):
        prediction = self.generate(
            question=question,
            specification=specification,
        )

        queries: list[str] = []
        seen: set[str] = set()

        for query in prediction.queries:
            cleaned = query.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                queries.append(cleaned)

        if not queries:
            raise ValueError("Query generator produced no usable queries.")

        return dspy.Prediction(queries=queries[:6])


# =====================================================================
# EVIDENCE EXTRACTION
# =====================================================================

EvidenceStance = Literal["supports", "contradicts", "neutral"]

TemporalRelevance = Literal[
    "satisfied",
    "violated",
    "not_applicable",
    "unclear",
]

EvidenceQuality = Literal["high", "medium", "low"]


class ExtractedEvidence(BaseModel):
    """
    Evidence extracted from exactly one stored passage.
    
    The passage must describe the SAME event instance as the specification:
    same participants, same date, same competition and level (e.g. men's vs
    women's) and same season. Set event_date to the date of the event the
    passage describes, copied from the passage text or title, or null if none
    is stated. Never infer a date. If it differs from the specification's
    start_time/deadline date, or the passage concerns a different season or
    level, set temporal_relevance="violated". If no date is stated, set
    temporal_relevance="unclear".
    """

    model_config = ConfigDict(extra="forbid")

    relevant: bool
    factual_claim: str | None = None
    stance: EvidenceStance
    outcome_relevance: list[str] = Field(default_factory=list)
    temporal_relevance: TemporalRelevance
    evidence_quality: EvidenceQuality
    passage_ids: list[str] = Field(default_factory=list)
    event_date: str | None = None
    grounding_errors: list[str] = Field(default_factory=list)

    @field_validator("factual_claim")
    @classmethod
    def clean_claim(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class LLMEvidence(BaseModel):
    """What the model emits for ONE passage (kept small to cut output tokens).

    The passage must describe the SAME event instance as the specification:
    same participants, date, competition/level and season. event_date is the
    date of the event the passage describes, copied from the passage text or
    title; null if none is stated. Never infer a date.
    """

    model_config = ConfigDict(extra="forbid")

    relevant: bool
    factual_claim: str | None = None
    stance: EvidenceStance
    outcome_relevance: list[str] = Field(default_factory=list)
    temporal_relevance: TemporalRelevance
    evidence_quality: EvidenceQuality
    event_date: str | None = None


def _compact_spec(specification: ResolutionSpecification) -> str:
    """Only the fields the extractor needs, as minified JSON.

    Identical for every passage of a market, so it forms a shared prompt
    prefix that LM Studio / llama.cpp can reuse from its prompt cache.
    """
    keep = (
        "event", "resolution_condition", "outcomes", "threshold",
        "start_time", "deadline", "timezone", "designated_source", "task_type",
    )
    data = specification.model_dump()
    compact = {k: data[k] for k in keep if data.get(k) not in (None, "", [])}
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


class ExtractEvidence(dspy.Signature):
    """Extract resolution-relevant facts from ONE passage. Use only the
    passage; do not use memory; do not resolve the market.

    relevant=true when the passage states a concrete fact (a result, score,
    number, date, announcement) about the SAME event instance (participants,
    date, competition/level, season) that bears on the resolution condition.
    Fill every requested output field with its declared JSON type. Do not
    echo the inputs or put the output fields inside one quoted string.
    A final score for the right event IS relevant even if the passage does not
    restate the rules' fine print (for example "within 90 minutes"). Treat
    name variants and abbreviations of the same team, person or organization
    as the same entity. In an "A 3-1 B" headline, A's score is listed first.

    Keep factual_claim under 15 words.

    outcome_relevance: the outcome(s), as exact strings from the
    specification's outcomes, that the passage's facts imply once any
    threshold is applied. List exactly one outcome when the facts determine
    it; list none when they do not. Never list every outcome. stance is
    "supports" when the facts imply the outcome you listed.

    Worked example. Market "Will Team A beat Team B on 2026-01-05?", outcomes
    ["Yes","No"]. Passage title "Team B 3-1 Team A (Jan 5, 2026) Final Score".
    Output: relevant=true, factual_claim="Team B beat Team A 3-1",
    stance="supports", outcome_relevance=["No"],
    temporal_relevance="satisfied", evidence_quality="high",
    event_date="2026-01-05".

    If the passage's date, season or level differs from the specification,
    temporal_relevance="violated". If it states no date,
    temporal_relevance="unclear". event_date: the date of the described
    event, copied from the text or title, else null; never infer it.

    """

    specification_json: str = dspy.InputField(
        desc="Compact resolution specification."
    )
    passage_title: str | None = dspy.InputField()
    published_at: str | None = dspy.InputField()
    passage_text: str = dspy.InputField()

    # Keep outputs flat. Some local chat models serialize a nested Pydantic
    # output as a quoted string instead of the required JSON object, which
    # makes the adapter fail before evidence validation can run.
    relevant: bool = dspy.OutputField(desc="Whether this passage is relevant.")
    factual_claim: str = dspy.OutputField(
        desc="A concise factual claim from the passage, or an empty string."
    )
    stance: str = dspy.OutputField(
        desc="supports, contradicts, or neutral."
    )
    outcome_relevance: list[str] = dspy.OutputField(
        desc="Exact implied outcome labels, or an empty list."
    )
    temporal_relevance: str = dspy.OutputField(
        desc="satisfied, violated, not_applicable, or unclear."
    )
    evidence_quality: str = dspy.OutputField(
        desc="high, medium, or low."
    )
    event_date: str = dspy.OutputField(
        desc="Event date copied from the passage as ISO YYYY-MM-DD, or empty string."
    )


class RelevanceGate(dspy.Signature):
    """Quick screen with HIGH RECALL: could this ONE passage help resolve the
    market?

    Answer true if the passage reports a result, score, number, date or
    announcement about the same event (same participants and date), even if
    it does not restate every detail of the rules (for example "within 90
    minutes"). Treat name variants and abbreviations of the same team,
    person or organization as the same entity. In an "A 3-1 B" headline,
    A's score is listed first.

    Answer false only for: previews or predictions with no result, a
    different date, season or level, or general pages with no result for the
    event. When unsure, answer true.
    """

    specification_json: str = dspy.InputField(
        desc="Compact resolution specification."
    )
    passage_title: str | None = dspy.InputField()
    passage_text: str = dspy.InputField()

    relevant: bool = dspy.OutputField()


class EvidenceExtractor(dspy.Module):
    def __init__(self, use_gate: bool = True, verbose: bool = False) -> None:
        super().__init__()
        self.use_gate = use_gate
        self.verbose = verbose
        # Generation is the expensive part on a slow local model, so a
        # yes/no gate runs first and the full structured extraction only
        # runs for passages that pass it. Passages that obviously look like a
        # result page for this event skip the LLM gate (_looks_like_result).
        self.gate = dspy.Predict(RelevanceGate)
        # Predict, not ChainOfThought: no extra "reasoning" output field.
        self.extract = dspy.Predict(ExtractEvidence)

    def _log_gate(self, passage: RetrievedPassage, verdict: str, how: str) -> None:
        if self.verbose:
            print(
                f"[gate] {passage.passage_id[:12]} {verdict} ({how}) | "
                f"{(passage.title or '')[:70]}",
                flush=True,
            )

    def forward(
        self,
        specification: ResolutionSpecification,
        passage: RetrievedPassage,
    ):
        spec_json = _compact_spec(specification)

        # Boilerplate wastes tokens and distracts small models. The stored
        # passage (audit record) is unchanged; only the model input is cleaned.
        text = _clean_passage_text(passage.text)

        if self.use_gate:
            if _looks_like_result(passage.title, text, specification):
                self._log_gate(passage, "PASS", "fast-accept: score + names + date")
            else:
                gate = self.gate(
                    specification_json=spec_json,
                    passage_title=passage.title,
                    passage_text=text,
                )
                passed = _as_bool(gate.relevant)
                self._log_gate(passage, "PASS" if passed else "FAIL", "llm")
                if not passed:
                    return dspy.Prediction(
                        source_id=passage.source_id,
                        passage_id=passage.passage_id,
                        evidence=ExtractedEvidence(
                            relevant=False,
                            stance="neutral",
                            temporal_relevance="not_applicable",
                            evidence_quality="low",
                        ),
                    )

        prediction = self.extract(
            specification_json=spec_json,
            passage_title=passage.title,
            published_at=passage.published_at,
            passage_text=text,
        )

        raw_outcomes = prediction.outcome_relevance
        if isinstance(raw_outcomes, str):
            raw_outcomes = [raw_outcomes] if raw_outcomes.strip() else []
        if not isinstance(raw_outcomes, list):
            raw_outcomes = []

        llm_evidence = LLMEvidence.model_validate({
            "relevant": _as_bool(prediction.relevant),
            "factual_claim": prediction.factual_claim or None,
            "stance": _choice_or(
                prediction.stance,
                ("supports", "contradicts", "neutral"),
                "neutral",
            ),
            "outcome_relevance": raw_outcomes,
            "temporal_relevance": _choice_or(
                prediction.temporal_relevance,
                ("satisfied", "violated", "not_applicable", "unclear"),
                "unclear",
            ),
            "evidence_quality": _choice_or(
                prediction.evidence_quality,
                ("high", "medium", "low"),
                "low",
            ),
            "event_date": prediction.event_date or None,
        })

        # passage_ids is set by code, never by the model.
        evidence = ExtractedEvidence(
            **llm_evidence.model_dump(),
            passage_ids=[passage.passage_id] if llm_evidence.relevant else [],
        )

        invalid_outcomes = [
            outcome
            for outcome in evidence.outcome_relevance
            if outcome not in specification.outcomes
        ]

        if invalid_outcomes:
            raise ValueError(
                f"Evidence extractor invented outcomes: {invalid_outcomes}"
            )

        if evidence.relevant:
            source_text = f"{passage.title or ''}\n{text}"
            if evidence.factual_claim and not _claim_numbers_grounded(
                evidence.factual_claim, source_text
            ):
                evidence.grounding_errors.append("claim contains a number absent from the passage")
            target = _spec_target_date(specification)
            if target and specification.task_type in ("event_result", "numerical_threshold"):
                # A model-reported event date is not enough: the source itself
                # must state the full target date to establish the fixture.
                if not _mentions_exact_year_date(source_text, target):
                    evidence.grounding_errors.append("passage does not state the exact target event date")
            captured = _to_date(passage.retrieved_at)
            published = _to_date(passage.published_at)
            if target and captured and captured < target:
                evidence.grounding_errors.append("archive snapshot predates the target event")
            elif target and captured is None and published and published < target:
                evidence.grounding_errors.append("source publication predates the target event")
            if evidence.grounding_errors:
                evidence.relevant = False
                evidence.stance = "neutral"
                evidence.outcome_relevance = []

            # Code-verified date: small models often leave event_date null even
            # when the title states it. If the passage itself mentions the
            # target date, fill it in. A model-reported date that DISAGREES
            # is left alone and caught by _event_date_matches below.
            target = _spec_target_date(specification)
            if (
                specification.task_type == "event_result"
                and
                target is not None
                and not evidence.event_date
                and evidence.temporal_relevance != "violated"
                and _mentions_date(
                    f"{passage.title or ''} {text}", _date_patterns(target)
                )
            ):
                evidence.event_date = target.isoformat()
                if evidence.temporal_relevance in ("unclear", "not_applicable"):
                    evidence.temporal_relevance = "satisfied"

            match = _event_temporal_matches(evidence.event_date, specification)
            if match is False:
                evidence.temporal_relevance = "violated"
            elif match is None and evidence.temporal_relevance == "satisfied":
                evidence.temporal_relevance = "unclear"

        return dspy.Prediction(
            source_id=passage.source_id,
            passage_id=passage.passage_id,
            evidence=evidence,
        )


# =====================================================================
# RESOLUTION
# =====================================================================

class RationaleClaim(BaseModel):
    """One auditable claim plus the stored passages supporting it."""

    model_config = ConfigDict(extra="forbid")

    claim: str
    passage_ids: list[str]

    @field_validator("claim")
    @classmethod
    def require_claim(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("claim must not be empty")
        return cleaned

class ResolutionDecision(BaseModel):
    """Evidence-grounded market resolution before citation verification."""

    model_config = ConfigDict(extra="forbid")

    outcome: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_sufficient: bool
    supporting_source_ids: list[str] = Field(default_factory=list)
    contradicting_source_ids: list[str] = Field(default_factory=list)
    temporal_conditions_satisfied: bool
    abstain_reason: str | None = None
    rationale_claims: list[RationaleClaim] = Field(default_factory=list)


class ResolveMarket(dspy.Signature):
    """Resolve the market using ONLY the parsed rules and supplied evidence.

    Never fill an evidence gap from model memory.

    Return outcome="ABSTAIN" when:
    - required evidence is missing,
    - retrieved evidence is materially contradictory,
    - temporal conditions cannot be verified,
    - a designated source is required but not adequately represented,
    - more than one outcome remains consistent with the evidence,
    - any fact needed to apply the rule is unresolved.

    Every rationale claim must cite one or more supplied passage IDs.
    Do not include uncited factual claims.
    """

    question: str = dspy.InputField()
    specification: ResolutionSpecification = dspy.InputField()
    evidence_json: str = dspy.InputField(
        desc="Structured evidence extracted only from stored retrieved passages."
    )

    decision: ResolutionDecision = dspy.OutputField()

def _normalize_source_ids(
    ids: list[str],
    evidence_items: list[dict[str, Any]],
) -> list[str]:
    """Map any psg_ passage IDs the model returned back to their src_ IDs."""
    passage_to_source = {
        item["passage_id"]: item["source_id"] for item in evidence_items
    }
    out: list[str] = []
    for value in ids:
        value = passage_to_source.get(value, value)
        if value not in out:
            out.append(value)
    return out

class Resolver(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        # Same flag also applies to standalone optimize_resolver.py.
        predictor = dspy.ChainOfThought if env_flag("ORACLE_RESOLVE_COT", True) else dspy.Predict
        self.resolve = predictor(ResolveMarket)

    def forward(
        self,
        question: str,
        specification: ResolutionSpecification,
        evidence_items: list[dict[str, Any]],
    ):
        prediction = self.resolve(
            question=question,
            specification=specification,
            evidence_json=json.dumps(evidence_items, ensure_ascii=False),
        )

        decision = prediction.decision

        if not isinstance(decision, ResolutionDecision):
            decision = ResolutionDecision.model_validate(decision)

        allowed_outcomes = set(specification.outcomes) | {"ABSTAIN"}

        if decision.outcome not in allowed_outcomes:
            raise ValueError(
                f"Resolver returned invalid outcome {decision.outcome!r}. "
                f"Allowed: {sorted(allowed_outcomes)}"
            )

        decision.supporting_source_ids = _normalize_source_ids(
            decision.supporting_source_ids, evidence_items
        )
        decision.contradicting_source_ids = _normalize_source_ids(
            decision.contradicting_source_ids, evidence_items
        )

        # Enforce a consistent abstention representation.
        if decision.outcome == "ABSTAIN":
            decision.evidence_sufficient = False

            if decision.abstain_reason is None:
                decision.abstain_reason = (
                    "Evidence is insufficient or contradictory."
                )

        return dspy.Prediction(decision=decision)

# =====================================================================
# CITATION VERIFIER
# =====================================================================

class CitationVerifier:
    """Deterministically verify that all rationale claims cite stored passages.

    This step intentionally does not use an LLM.

    If citation integrity or resolution invariants fail, the oracle fails
    closed and returns ABSTAIN.
    """

    @staticmethod
    def verify(
        *,
        specification: ResolutionSpecification,
        stored_passages: list[RetrievedPassage],
        decision: ResolutionDecision,
        evidence_items: list[dict[str, Any]] | None = None,
    ) -> tuple[ResolutionDecision, dict[str, Any]]:

        passage_by_id = {
            passage.passage_id: passage
            for passage in stored_passages
        }

        known_source_ids = {
            passage.source_id
            for passage in stored_passages
        }

        errors: list[str] = []
        evidence_by_passage = {
            item.get("passage_id"): item for item in (evidence_items or [])
            if item.get("passage_id")
        }
        cited_passage_ids: set[str] = set()

        # -------------------------------------------------------------
        # Verify every rationale claim has real stored citations.
        # -------------------------------------------------------------
        for index, claim in enumerate(decision.rationale_claims):
            if not claim.passage_ids:
                errors.append(
                    f"rationale claim {index} has no passage citation"
                )
                continue

            for passage_id in claim.passage_ids:
                if passage_id not in passage_by_id:
                    errors.append(
                        f"rationale claim {index} cites unknown "
                        f"passage_id {passage_id!r}"
                    )
                else:
                    cited_passage_ids.add(passage_id)
                    passage = passage_by_id[passage_id]
                    blob = f"{passage.title or ''}\n{passage.text}"
                    if not _claim_numbers_grounded(claim.claim, blob):
                        errors.append(f"rationale claim {index} contains a number absent from passage {passage_id}")
                    target = _spec_target_date(specification)
                    if specification.task_type == "event_result" and target and not _mentions_exact_year_date(blob, target):
                        errors.append(f"passage {passage_id} does not state the exact target event date")
                    for participant_terms in _event_participant_terms(specification):
                        if not any(re.search(rf"\b{re.escape(term)}\b", blob, re.I) for term in participant_terms):
                            errors.append(f"passage {passage_id} does not name event participant {participant_terms!r}")
                    item = evidence_by_passage.get(passage_id)
                    if evidence_items is not None and (not item or not item.get("relevant") or item.get("grounding_errors")):
                        errors.append(f"passage {passage_id} has no grounded relevant extraction")
                    captured = _to_date(passage.retrieved_at)
                    if target and captured and captured < target:
                        errors.append(f"passage {passage_id} was archived before the target event")

        # -------------------------------------------------------------
        # Verify source IDs exist.
        # -------------------------------------------------------------
        for field_name, values in [
            ("supporting_source_ids", decision.supporting_source_ids),
            ("contradicting_source_ids", decision.contradicting_source_ids),
        ]:
            unknown = [
                source_id
                for source_id in values
                if source_id not in known_source_ids
            ]

            if unknown:
                errors.append(
                    f"{field_name} contains unknown source IDs: {unknown}"
                )

        cited_source_ids = {
            passage_by_id[passage_id].source_id
            for passage_id in cited_passage_ids
        }

        # Every supporting source should appear in at least one cited passage.
        uncited_supporting_sources = [
            source_id
            for source_id in decision.supporting_source_ids
            if source_id not in cited_source_ids
        ]

        if uncited_supporting_sources:
            errors.append(
                "supporting sources not represented in rationale citations: "
                f"{uncited_supporting_sources}"
            )

        # -------------------------------------------------------------
        # Non-abstention invariants.
        # -------------------------------------------------------------
        if decision.outcome != "ABSTAIN":

            if decision.outcome not in specification.outcomes:
                errors.append(
                    "non-abstaining outcome is not in specification.outcomes"
                )

            if not decision.evidence_sufficient:
                errors.append(
                    "non-abstaining resolution has evidence_sufficient=false"
                )

            if not decision.supporting_source_ids:
                errors.append(
                    "non-abstaining resolution has no supporting sources"
                )

            if not decision.rationale_claims:
                errors.append(
                    "non-abstaining resolution has no rationale claims"
                )

            has_temporal_constraint = bool(
                specification.start_time
                or specification.deadline
                or specification.task_type == "temporal_event"
            )

            if (
                has_temporal_constraint
                and not decision.temporal_conditions_satisfied
            ):
                errors.append(
                    "temporal conditions were not verified"
                )

        verified = len(errors) == 0

        audit = {
            "verified": verified,
            "errors": errors,
            "cited_passage_ids": sorted(cited_passage_ids),
            "cited_source_ids": sorted(cited_source_ids),
        }

        if verified:
            return decision, audit

        forced_abstention = ResolutionDecision(
            outcome="ABSTAIN",
            confidence=0.0,
            evidence_sufficient=False,
            supporting_source_ids=decision.supporting_source_ids,
            contradicting_source_ids=decision.contradicting_source_ids,
            temporal_conditions_satisfied=False,
            abstain_reason=(
                "Citation/evidence verification failed: "
                + "; ".join(errors)
            ),
            # Do not return unverified claims as if the audit had approved
            # them. The citation_audit retains the specific failure reasons.
            rationale_claims=[],
        )

        return forced_abstention, audit


# =====================================================================
# COMPLETE ORACLE
# =====================================================================

FINAL_RESOLUTION_FIELDS = [
    "outcome",
    "confidence",
    "evidence_sufficient",
    "supporting_source_ids",
    "contradicting_source_ids",
    "temporal_conditions_satisfied",
    "abstain_reason",
]


TRUSTED_SOURCE_TYPES = {
    "official_primary",
    "specialized",
    "independent_reporting",
}


def _is_usable_evidence(
    item: dict[str, Any],
    specification: ResolutionSpecification,
) -> bool:
    if not item.get("relevant", True) or item.get("grounding_errors"):
        return False
    temporal = item["temporal_relevance"]

    if temporal == "violated":
        return False

    has_date_constraint = bool(
        specification.start_time
        or specification.deadline
        or specification.task_type == "event_result"
        or specification.task_type == "temporal_event"
    )
    if has_date_constraint:
        date_match = _event_temporal_matches(item.get("event_date"), specification)
        if date_match is False:
            return False
        # Event results and explicit date windows require a dated event fact;
        # an LLM's "satisfied" label alone cannot establish the date.
        if date_match is None and (
            specification.task_type in ("event_result", "temporal_event")
            or (specification.start_time and specification.deadline)
        ):
            return False

    return True


def _no_by_default_is_applicable(specification: ResolutionSpecification) -> bool:
    """Limit the no-evidence default to binary occurrence questions."""
    labels = {outcome.strip().casefold() for outcome in specification.outcomes}
    return (
        specification.task_type in ("temporal_event", "count_or_statement")
        and labels == {"yes", "no"}
    )


def _default_no_record(
    *,
    market_id: str,
    specification: ResolutionSpecification,
    queries: list[str],
    stored_passages: list[RetrievedPassage],
    evidence_items: list[dict[str, Any]],
    queries_executed: list[str],
) -> dict[str, Any]:
    """Resolve an occurrence market No when no usable evidence supports Yes."""
    no_outcome = next(
        outcome for outcome in specification.outcomes
        if outcome.strip().casefold() == "no"
    )
    return {
        "market_id": market_id,
        "specification": specification.model_dump(),
        "queries": queries,
        "queries_executed": queries_executed,
        "stored_passages": [asdict(passage) for passage in stored_passages],
        "evidence": evidence_items,
        "rationale_claims": [],
        "citation_audit": {
            "verified": True,
            "errors": [],
            "cited_passage_ids": [],
            "cited_source_ids": [],
            "basis": "No factual claim was made; this is the configured no-evidence default.",
        },
        "resolution_basis": "no_usable_evidence_supports_yes",
        "resolution": {
            "outcome": no_outcome,
            "confidence": 0.5,
            "evidence_sufficient": True,
            "supporting_source_ids": [],
            "contradicting_source_ids": [],
            "temporal_conditions_satisfied": False,
            "abstain_reason": None,
        },
    }


def _supports_outcome(evidence_items: list[dict[str, Any]], outcome: str) -> bool:
    return any(
        item.get("stance") == "supports"
        and outcome in item.get("outcome_relevance", [])
        for item in evidence_items
    )


_MARKET_PRICE_QUERY = re.compile(
    r"\b(?:yes|no)\s+option\b.{0,100}\bpric(?:e|ed|ing)\b|"
    r"\boptions?\s+priced\s+relative\b|\bmarket\s+odds\b|"
    r"\boutcome\s+prices?\b",
    re.I,
)


def _transform_search_query(query: str, specification, question: str = "") -> str:
    """Turn model prose into a compact real-world evidence search.

    Queries about prediction-market option prices are not evidence for the
    underlying event, except when the actual resolution task is a numeric
    price threshold. Quoted market titles are unwrapped so search engines see
    the event itself rather than a market-page lookup.
    """
    query = re.sub(r"\s+", " ", (query or "")).strip()
    if not query:
        return ""

    replacements = {
        "question": question,
        "event": specification.event,
        "resolution_condition": specification.resolution_condition,
        "start_time": specification.start_time or "",
        "deadline": specification.deadline or "",
        "threshold": str(specification.threshold or ""),
        "outcomes": " ".join(specification.outcomes),
    }
    for key, value in replacements.items():
        query = re.sub(
            rf"\[##\s*{re.escape(key)}\s*##\]", str(value), query, flags=re.I
        )
    if re.search(r"\[##.*?##\]", query):
        return ""

    if (
        specification.task_type != "numerical_threshold"
        and _MARKET_PRICE_QUERY.search(query)
    ):
        return ""

    # Queries like `... in the 'Will Team A beat Team B?' market` often
    # bury the event name in market-site boilerplate. Keep the quoted title.
    market_wrapper = re.search(
        r"(?P<prefix>.*?)\b(?:in|for)\s+the\s+['\"](?P<title>.{8,180}?)['\"]\s+market\b",
        query,
        flags=re.I,
    )
    if market_wrapper:
        prefix = market_wrapper.group("prefix").strip()
        title = market_wrapper.group("title").strip()

        def comparable(value: str) -> str:
            value = re.sub(r"^(?:will|would|does|did|is|are|was|were|has|have)\s+", "", value, flags=re.I)
            return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

        prefix_key, title_key = comparable(prefix), comparable(title)
        replacement = (
            title
            if prefix_key and (prefix_key in title_key or title_key in prefix_key)
            else " ".join(part for part in (prefix, title) if part)
        )
        query = query[:market_wrapper.start()] + replacement + query[market_wrapper.end():]
    query = re.sub(r"\b(?:on Polymarket|prediction market)\b", " ", query, flags=re.I)
    query = query.strip(" \t\r\n?!.,;:")
    query = re.sub(r"^(?:will|would|does|did|is|are|was|were|has|have)\s+", "", query, flags=re.I)
    return re.sub(r"\s+", " ", query).strip()


def _merge_query_plan(deterministic: list[str], generated: list[str], specification, question: str = "") -> list[str]:
    """Prioritize grounded queries, then add distinct model suggestions."""
    merged: list[str] = []
    seen: set[str] = set()
    for query in [*deterministic, *generated]:
        cleaned = _transform_search_query(query, specification, question)
        if not cleaned:
            if query.strip():
                reason = (
                    "prediction-market pricing is not the resolution fact"
                    if (
                        specification.task_type != "numerical_threshold"
                        and _MARKET_PRICE_QUERY.search(query)
                    )
                    else "query became empty during cleanup"
                )
                print(
                    f"[query-plan] dropped ({reason}): {query[:180]}",
                    flush=True,
                )
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            merged.append(cleaned)
        if len(merged) >= 6:
            break
    return merged


def deterministic_queries(market, specification):
    """Conservative, metadata-led queries; never use closure time or labels."""
    question = ' '.join(market['question'].split()).rstrip('?')
    topic = str(market.get('topic_suggested') or '').lower()
    tags = ' '.join(map(str, market.get('tags') or [])).lower()
    slug = str(market.get('event_slug') or '')
    raw = market['question'] + '\n' + market['rules']
    dates = re.findall(r'\b\d{4}-\d{2}-\d{2}\b', raw)
    # Sports schedules can disambiguate a partial event date, not a rule deadline.
    sports = topic == 'sports' or 'sports' in tags
    day = ''
    if sports and specification.task_type == 'event_result':
        slug_date = re.search(r'\d{4}-\d{2}-\d{2}$', slug)
        scheduled = str(market.get('scheduled_end_at') or '')[:10]
        if dates:
            day = dates[0] if len(set(dates)) == 1 else ''
        elif slug_date and (not scheduled or abs((_to_date(slug_date.group()) - _to_date(scheduled)).days) <= 1):
            day = slug_date.group()
        # Never override a conflicting explicit year in rules.
        if day and re.findall(r'\b20\d{2}\b', raw) and day[:4] not in re.findall(r'\b20\d{2}\b', raw):
            day = ''
    if not day:
        day = ' '.join(dict.fromkeys(dates)) if len(set(dates)) <= 2 else ''
    if not day:
        start = _to_date(specification.start_time)
        deadline = _to_date(specification.deadline)
        if start and deadline and start != deadline:
            day = (
                f"{start.strftime('%B %d, %Y')} through "
                f"{deadline.strftime('%B %d, %Y')}"
            )
        elif start or deadline:
            point = start or deadline
            day = point.strftime('%B %d, %Y')
    event = question
    if sports:
        suffix = 'final score result' if specification.task_type == 'event_result' else 'official results statistics'
    elif topic in {'crypto', 'economics', 'weather', 'politics'}:
        suffix = {'crypto':'historical data', 'economics':'official data release', 'weather':'historical observations', 'politics':'official results announcement'}[topic]
    else:
        suffix = 'official report result'
    # The original question is safer than hallucinated required_evidence.
    q = ' '.join(x for x in (event, day, suffix) if x)
    parsed_event_query = ' '.join(
        x for x in (specification.event, day, suffix) if x
    )
    source = market.get('resolution_source') or specification.designated_source or ''
    match = re.search(r'https?://[^\s,;]+', str(source))
    host = urlparse(match.group()).hostname if match else None
    queries = [q]
    if parsed_event_query.casefold() != q.casefold():
        queries.append(parsed_event_query)
    if host and not any(x in host.lower() for x in ('polymarket', 'kalshi', 'uma.xyz')):
        queries.append(f'site:{host} {specification.event} {day}'.strip())
    return list(dict.fromkeys(queries))


def direct_score_decision(market, spec, evidence, passages):
    """Very narrow zero-LLM route: explicit winner-only rules and final score title.

    Do not trust the extractor's proposed outcome alone. All other rules, including
    exceptions, thresholds, yes/no markets and ambiguous score formatting, escalate.
    """
    if spec.task_type != 'event_result' or spec.threshold is not None or spec.exceptions:
        return None
    if len(spec.outcomes) != 2 or set(spec.outcomes) == {'Yes', 'No'}:
        return None
    if str(market.get('topic_suggested','')).lower() != 'sports':
        return None
    raw = market['rules'].strip()
    # Accept only the exact simple two-clause rule format; reject extra conditions.
    a,b = spec.outcomes
    clauses = [rf'If (?:the )?{re.escape(x)} (?:win|wins),? (?:the|this) market will resolve to ["“]{re.escape(x)}["”]\.?' for x in (a,b)]
    if not re.fullmatch(r'\s*'+clauses[0]+r'\s*'+clauses[1]+r'\s*', raw, re.I):
        return None
    # Require an unambiguous event day from the event slug, consistent with parser.
    m = re.search(r'\d{4}-\d{2}-\d{2}$', str(market.get('event_slug','')))
    if not m or _spec_target_date(spec) != _to_date(m.group()):
        return None
    day = _to_date(m.group())
    if not day or (spec.start_time and spec.deadline and _to_date(spec.start_time) != _to_date(spec.deadline)):
        return None
    if not evidence or any(i.get('stance') == 'contradicts' for i in evidence):
        return None
    # Only a final-score title with explicit team-to-score association qualifies.
    date_forms = [day.isoformat(), f'{day:%B} {day.day}, {day.year}', f'{day:%b} {day.day}, {day.year}']
    source_url = str(market.get('resolution_source') or spec.designated_source or '')
    host = urlparse(source_url).hostname
    byid = {p.passage_id:p for p in passages}
    matches = []
    for i in evidence:
        p = byid.get(i['passage_id'])
        if not p or p.source_type not in TRUSTED_SOURCE_TYPES or i.get('temporal_relevance') != 'satisfied':
            continue
        title = p.title or ''
        if not re.search(r'\bfinal(?: score)?\b', title, re.I) or not any(d.lower() in title.lower() for d in date_forms):
            continue
        if source_url and not host:
            return None
        actual_host = urlparse(p.url or '').hostname or ''
        if host and not (actual_host == host or actual_host.endswith('.'+host)):
            continue
        scores = []
        for team in (a,b):
            match = re.search(r'(?<!\w)'+re.escape(team)+r'\s+(\d{1,3})(?![\d-])',title,re.I)
            if not match:
                break
            scores.append(int(match.group(1)))
        if len(scores)!=2 or scores[0]==scores[1]:
            continue
        winner = (a,b)[scores[1]>scores[0]]
        if i.get('outcome_relevance') != [winner] or i.get('stance') != 'supports':
            return None
        matches.append((winner,p,actual_host))
    if not matches or len({x[0] for x in matches})!=1:
        return None
    winner=matches[0][0]
    if any(i.get('stance')=='supports' and any(o!=winner for o in i.get('outcome_relevance',[])) for i in evidence):
        return None
    if not host and (len({x[2] for x in matches if x[2]})<2 or not any(x[1].source_type=='official_primary' for x in matches)):
        return None
    return ResolutionDecision(outcome=winner, confidence=0.95, evidence_sufficient=True,
        supporting_source_ids=sorted({p.source_id for _,p,_ in matches}),
        temporal_conditions_satisfied=True,
        rationale_claims=[RationaleClaim(claim=p.title, passage_ids=[p.passage_id]) for _,p,_ in matches])


def direct_temperature_range_decision(spec, evidence, passages):
    """Apply an explicit temperature range to a passage-grounded observation."""
    if spec.task_type != "numerical_threshold" or len(spec.outcomes) != 2:
        return None
    yes = next((o for o in spec.outcomes if o.strip().casefold() == "yes"), None)
    no = next((o for o in spec.outcomes if o.strip().casefold() == "no"), None)
    if yes is None or no is None:
        return None
    threshold = str(spec.threshold or spec.resolution_condition or "")
    bounds = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(-?\d+(?:\.\d+)?)\s*°?\s*([FC])", threshold, re.I)
    if not bounds:
        bounds = re.search(r"between\s+(-?\d+(?:\.\d+)?)\s*(?:-|and|to)\s*(-?\d+(?:\.\d+)?)\s*°?\s*([FC])", threshold, re.I)
    if not bounds:
        return None
    low, high = sorted((float(bounds.group(1)), float(bounds.group(2))))
    unit = bounds.group(3).upper()
    by_id = {p.passage_id: p for p in passages}
    candidates = []
    for item in evidence:
        if not item.get("relevant") or item.get("grounding_errors") or item.get("stance") == "neutral":
            continue
        passage = by_id.get(item.get("passage_id"))
        claim = item.get("factual_claim") or ""
        if (passage is None or passage.source_type not in TRUSTED_SOURCE_TYPES
            or not _claim_numbers_grounded(claim, f"{passage.title or ''} {passage.text}")):
            continue
        reading = re.search(rf"(-?\d+(?:\.\d+)?)\s*°?\s*{unit}\b", claim, re.I)
        if not reading:
            continue
        value = float(reading.group(1))
        candidates.append((yes if low <= value <= high else no, passage, claim))
    if not candidates or len({x[0] for x in candidates}) != 1:
        return None
    outcome = candidates[0][0]
    selected = [(passage, claim) for label, passage, claim in candidates if label == outcome]
    return ResolutionDecision(
        outcome=outcome, confidence=0.95, evidence_sufficient=True,
        supporting_source_ids=sorted({p.source_id for p, _ in selected}),
        temporal_conditions_satisfied=True,
        rationale_claims=[RationaleClaim(claim=claim, passage_ids=[p.passage_id]) for p, claim in selected],
    )


class EvidenceGroundedOracle:
    """Complete single-node evidence-grounded oracle."""

    def __init__(
        self,
        retriever: ControlledRetriever,
        *,
        top_k_per_query: int = 5,
        extract_workers: int = 1,
        max_extract: int = 8,
        early_stop: bool = True,
        min_decisive_sources: int = 1,
        debug_early_stop: bool = True,
        drain_in_flight: bool = True,
        relevance_gate: bool = True,
        debug_gate: bool = True,
        min_term_coverage: float = 0.25,
        require_cutoff: bool = True,
    ) -> None:
        model = get_configured_lm()
        relevance_gate = env_flag("ORACLE_RELEVANCE_GATE", relevance_gate)
        extract_workers = int(os.getenv("ORACLE_EXTRACT_WORKERS", str(extract_workers)))
        if extract_workers < 1:
            raise ValueError("ORACLE_EXTRACT_WORKERS must be positive")
        self.require_cutoff = require_cutoff
        self.min_term_coverage = float(
            os.getenv("ORACLE_MIN_TERM_COVERAGE", str(min_term_coverage))
        )
        if not 0.0 <= self.min_term_coverage <= 1.0:
            raise ValueError("ORACLE_MIN_TERM_COVERAGE must be between 0 and 1")
        self.drain_in_flight = drain_in_flight
        self.debug_early_stop = debug_early_stop
        self.early_stop = early_stop
        self.min_decisive_sources = min_decisive_sources
        self.extract_workers = extract_workers
        self.max_extract = max_extract
        self.rule_parser = RuleParser()
        query_cot = env_flag("ORACLE_QUERY_COT", True)
        self.query_generator = QueryGenerator(use_cot=query_cot)
        self.retriever = retriever
        self.evidence_extractor = EvidenceExtractor(
            use_gate=relevance_gate, verbose=debug_gate
        )
        self.resolver = Resolver()
        if model is not None:
            for module in (
                self.rule_parser,
                self.query_generator,
                self.evidence_extractor,
                self.resolver,
            ):
                module.set_lm(model)
        print(
            f"[model] all stages use one model; query_cot={query_cot}; "
            f"gate={relevance_gate}; workers={extract_workers}",
            flush=True,
        )
        self.adaptive_resolution = env_flag("ORACLE_ADAPTIVE_RESOLUTION", False)
        self.deterministic_query_mode = env_flag("ORACLE_DETERMINISTIC_QUERIES", False)
        self.fast_resolver = None
        if self.adaptive_resolution and model is not None:
            self.fast_resolver = Resolver()
            self.fast_resolver.resolve = dspy.Predict(ResolveMarket)
            self.fast_resolver.set_lm(model)
        self.stage_cache = None
        if env_flag("ORACLE_STAGE_CACHE", False):
            # Invalidate automatically on changes to source or schemas; manually bump
            # namespace when replacing weights under the same model alias.
            root = Path(__file__).parent
            version = digest([(f.name, sha256(f.read_bytes()).hexdigest()) for f in sorted(root.glob("*.py"))])
            self.stage_cache = StageCache(os.getenv("ORACLE_STAGE_CACHE_PATH", "outputs/cache/stages.sqlite3"),
                namespace=version + ":" + os.getenv("ORACLE_CACHE_NAMESPACE", "default"))
        self.citation_verifier = CitationVerifier()
        self.top_k_per_query = top_k_per_query

    def _cached_model(self, stage, module, inputs, encode, decode, extra=None):
        if self.stage_cache is None:
            return module(**inputs)
        key = {"model": module_fingerprint(module), "inputs": inputs, "extra": extra}
        # Use canonical JSON for Pydantic/dataclass inputs (not repr).
        key["inputs"] = {k: v.model_dump(mode="json") if isinstance(v, BaseModel)
                         else asdict(v) if isinstance(v, RetrievedPassage) else v for k,v in inputs.items()}
        cached = self.stage_cache.get(stage, key)
        if cached is not None:
            print(f"[cache] hit {stage}", flush=True)
            return decode(cached)
        result = module(**inputs)
        self.stage_cache.put(stage, key, encode(result))
        return result

    def _find_decisive(
        self,
        evidence_items: list[dict[str, Any]],
        specification: ResolutionSpecification,
        source_type_by_passage: dict[str, str | None],
        explain: bool = False,
        host_by_passage: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return evidence items that settle the market, or [] if none do.

        An item is decisive when ALL hold:
        - stance == "supports", evidence_quality == "high", has a claim
        - it points at exactly ONE outcome
        - temporal checks passed (date/season/level match was verified)
        - its source is from a trusted channel (official_primary only when
          the rules designate a source)
        Then, across all usable evidence so far:
        - decisive items agree on a single outcome
        - nothing usable supports a different outcome or contradicts it
        - at least `min_decisive_sources` distinct sources agree
        """
        usable = [
            item for item in evidence_items
            if _is_usable_evidence(item, specification)
        ]

        allowed = (
            {"official_primary"}
            if specification.designated_source
            else TRUSTED_SOURCE_TYPES
        )
        needs_temporal = bool(
            specification.start_time
            or specification.deadline
            or specification.task_type == "temporal_event"
        )

        decisive: list[dict[str, Any]] = []
        reasons: list[str] = []
        for item in usable:
            tag = item["passage_id"][:12]
            if item["stance"] != "supports":
                reasons.append(f"{tag}: stance={item['stance']}")
                continue
            if item["evidence_quality"] != "high" or not item.get("factual_claim"):
                reasons.append(f"{tag}: quality={item['evidence_quality']}")
                continue
            if len(item["outcome_relevance"]) != 1:
                reasons.append(f"{tag}: outcomes={item['outcome_relevance']}")
                continue
            source_type = source_type_by_passage.get(item["passage_id"])
            if source_type not in allowed:
                host = (host_by_passage or {}).get(item["passage_id"], "?")
                reasons.append(
                    f"{tag}: {host} is {source_type} (need {sorted(allowed)})"
                )
                continue
            temporal = item["temporal_relevance"]
            if not (
                temporal == "satisfied"
                or (temporal == "not_applicable" and not needs_temporal)
            ):
                reasons.append(f"{tag}: temporal={temporal}")
                continue
            decisive.append(item)

        if explain and self.debug_early_stop and not decisive:
            print(
                f"[early-stop] no decisive item among {len(evidence_items)} extracted "
                f"({len(usable)} usable): " + (" | ".join(reasons) or "nothing relevant"),
                flush=True,
            )

        outcomes = {item["outcome_relevance"][0] for item in decisive}
        if len(outcomes) != 1:
            return []
        outcome = next(iter(outcomes))

        for item in usable:
            if item in decisive:
                continue
            if item["stance"] == "supports" and any(
                o != outcome for o in item["outcome_relevance"]
            ):
                return []
            if item["stance"] == "contradicts" and outcome in item["outcome_relevance"]:
                return []

        if len({item["source_id"] for item in decisive}) < self.min_decisive_sources:
            return []

        return decisive

    def _select_for_extraction(
        self,
        specification: ResolutionSpecification,
        passages: list[RetrievedPassage],
    ) -> list[RetrievedPassage]:
        """One passage per source, ranked by cheap lexical overlap, capped."""
        terms = {
            t for t in re.findall(
                r"[a-z0-9]+",
                f"{specification.event} {specification.resolution_condition}".lower(),
            )
            if len(t) > 2
        }

        def score(p: RetrievedPassage) -> int:
            # Search results often state the relevant names in the headline
            # and omit them from the extracted body excerpt.
            text = f"{p.title or ''} {p.text}".lower()
            return sum(1 for t in terms if t in text)

        target = _spec_target_date(specification)
        patterns = _date_patterns(target) if target else []

        def dated(p: RetrievedPassage) -> bool:
            return bool(patterns) and _mentions_date(
                f"{p.title or ''} {p.text}", patterns
            )

        best: dict[str, RetrievedPassage] = {}
        for p in passages:
            if p.source_id not in best or score(p) > score(best[p.source_id]):
                best[p.source_id] = p

        # A passage must mention most of the event's own terms (team names,
        # competition...), not just generic words like "match" or "result".
        event_terms = {
            t for t in re.findall(r"[a-z0-9]+", specification.event.lower())
            if len(t) > 2
        }
        coverage_terms = event_terms if len(event_terms) >= 3 else terms

        def coverage(p: RetrievedPassage) -> float:
            text = f"{p.title or ''} {p.text}".lower()
            hits = sum(1 for t in coverage_terms if t in text)
            return hits / max(len(coverage_terms), 1)

        min_cov = getattr(self, "min_term_coverage", 0.4)
        candidates: list[RetrievedPassage] = []
        discarded_no_overlap = 0
        discarded_low_coverage = 0
        for passage in best.values():
            if score(passage) <= 0:
                discarded_no_overlap += 1
            elif coverage(passage) < min_cov:
                discarded_low_coverage += 1
            else:
                candidates.append(passage)

        channel_bonus = {
            "official_primary": 3,
            "specialized": 2,
            "independent_reporting": 1,
        }
        if not candidates and best:
            # Avoid discarding every result solely because exact words differ
            # (aliases, abbreviations, transliteration). The existing high-
            # recall LLM relevance gate still screens this small fallback batch.
            fallback_count = min(3, self.max_extract, len(best))
            candidates = sorted(
                best.values(),
                key=lambda p: (
                    score(p)
                    + channel_bonus.get(p.source_type or "", 0)
                    + (4 if dated(p) else 0)
                    + (
                        3
                        if _looks_like_result(
                            p.title, _clean_passage_text(p.text), specification
                        )
                        else 0
                    )
                ),
                reverse=True,
            )[:fallback_count]
            print(
                f"[select] no sources met lexical threshold; sending top "
                f"{len(candidates)} to the relevance gate",
                flush=True,
            )

        ranked = sorted(
            candidates,
            key=lambda p: (
                score(p)
                + channel_bonus.get(p.source_type or "", 0)
                + (4 if dated(p) else 0)
                + (
                    3
                    if _looks_like_result(
                        p.title, _clean_passage_text(p.text), specification
                    )
                    else 0
                )
            ),
            reverse=True,
        )
        date_note = (
            f"{sum(dated(p) for p in ranked)} mention {target.isoformat()}"
            if target else "no date in specification"
        )
        selected = ranked[: self.max_extract]
        discarded_by_cap = max(0, len(ranked) - len(selected))
        duplicate_source_passages = max(0, len(passages) - len(best))
        print(
            f"[select] candidates={len(passages)} unique_sources={len(best)} "
            f"eligible={len(ranked)} selected={len(selected)}; "
            f"dropped: no_term_overlap={discarded_no_overlap}, "
            f"low_event_coverage={discarded_low_coverage}, "
            f"duplicate_source_passages={duplicate_source_passages}, "
            f"extract_cap={discarded_by_cap}; "
            f"coverage_threshold={min_cov:.0%}; {date_note}",
            flush=True,
        )
        return selected

    def _extract_one(
        self,
        specification: ResolutionSpecification,
        passage: RetrievedPassage,
    ):
        """One extraction call with timing and token accounting."""
        started = time.monotonic()
        try:
            result = self._cached_model("extract", self.evidence_extractor,
                {"specification":specification,"passage":passage},
                lambda r: {"source_id":r.source_id,"passage_id":r.passage_id,"evidence":r.evidence.model_dump(mode="json")},
                lambda r: dspy.Prediction(source_id=r["source_id"],passage_id=r["passage_id"],evidence=ExtractedEvidence.model_validate(r["evidence"])),
                extra={"gate":self.evidence_extractor.use_gate})
        except Exception as exc:  # noqa: BLE001
            print(
                f"[extract] FAILED {passage.passage_id[:12]} after "
                f"{time.monotonic() - started:.1f}s: {exc}",
                flush=True,
            )
            return None

        # Recheck cached results too: extraction-stage caches may contain
        # evidence produced before these deterministic grounding rules.
        ev = result.evidence
        source_text = f"{passage.title or ''}\n{_clean_passage_text(passage.text)}"
        checks = []
        if ev.factual_claim and not _claim_numbers_grounded(ev.factual_claim, source_text):
            checks.append("claim contains a number absent from the passage")
        target = _spec_target_date(specification)
        if target and specification.task_type in ("event_result", "numerical_threshold") and not _mentions_exact_year_date(source_text, target):
            checks.append("passage does not state the exact target event date")
        captured = _to_date(passage.retrieved_at)
        published = _to_date(passage.published_at)
        if target and captured and captured < target:
            checks.append("archive snapshot predates the target event")
        elif target and captured is None and published and published < target:
            checks.append("source publication predates the target event")
        for check in checks:
            if check not in ev.grounding_errors:
                ev.grounding_errors.append(check)
        if ev.grounding_errors:
            ev.relevant = False
            ev.stance = "neutral"
            ev.outcome_relevance = []

        elapsed = time.monotonic() - started
        prompt = completion = 0
        try:
            usage = result.get_lm_usage() or {}
        except Exception:  # noqa: BLE001
            usage = {}
        for stats in usage.values():
            prompt += stats.get("prompt_tokens", 0) or 0
            completion += stats.get("completion_tokens", 0) or 0
        rate = f"{completion / elapsed:.0f} tok/s" if elapsed and completion else "n/a"
        print(
            f"[extract] {passage.passage_id[:12]} {elapsed:.1f}s "
            f"prompt={prompt} completion={completion} ({rate})",
            flush=True,
        )
        if self.debug_early_stop:
            ev = result.evidence
            print(
                f"[evidence] {passage.passage_id[:12]} relevant={ev.relevant} "
                f"stance={ev.stance} outcomes={ev.outcome_relevance} "
                f"quality={ev.evidence_quality} temporal={ev.temporal_relevance} "
                f"event_date={ev.event_date!r} "
                f"claim={ev.factual_claim!r}",
                flush=True,
            )
        return result

    def _extract_until_decisive(
        self,
        specification: ResolutionSpecification,
        passages: list[RetrievedPassage],
        evidence_items: list[dict[str, Any]],
        source_type_by_passage: dict[str, str | None],
    ) -> list[dict[str, Any]]:
        """Rolling-window extraction with early stopping.

        Keeps up to `extract_workers` LM Studio requests in flight. Whenever
        one finishes, its evidence is appended to `evidence_items` and the
        decisive check runs. Once evidence is decisive, no further passages
        are submitted. With drain_in_flight=True the requests already sent are
        still collected, so a late contradiction can cancel the early stop;
        with False they are abandoned (faster, but they keep occupying LM
        Studio slots until they finish).

        Passages are consumed in the order given (best-ranked first).
        Returns the decisive items, or [] if none.
        """

        def one(passage: RetrievedPassage):
            return self._extract_one(specification, passage)

        pending = list(passages)
        in_flight: dict[Any, RetrievedPassage] = {}
        decisive: list[dict[str, Any]] = []

        pool = ThreadPoolExecutor(max_workers=self.extract_workers)
        try:
            while in_flight or (pending and not decisive):
                while (
                    pending
                    and not decisive
                    and len(in_flight) < self.extract_workers
                ):
                    passage = pending.pop(0)
                    in_flight[pool.submit(one, passage)] = passage

                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)

                for future in done:
                    in_flight.pop(future)
                    extracted = future.result()
                    if extracted is None:
                        continue
                    evidence_items.append({
                        "source_id": extracted.source_id,
                        "passage_id": extracted.passage_id,
                        **extracted.evidence.model_dump(),
                    })

                if self.early_stop:
                    decisive = self._find_decisive(
                        evidence_items, specification, source_type_by_passage
                    )
                    if decisive and not self.drain_in_flight:
                        break
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        return decisive

    def _extract_parallel(
        self,
        specification: ResolutionSpecification,
        passages: list[RetrievedPassage],
    ) -> list[dict[str, Any]]:
        """Run the evidence extractor over passages concurrently.

        Results keep the ranked input order. A failure on one passage (bad
        JSON, validation error) drops that passage instead of the market.
        """

        def one(passage: RetrievedPassage):
            return self._extract_one(specification, passage)

        with ThreadPoolExecutor(max_workers=self.extract_workers) as pool:
            results = list(pool.map(one, passages))

        items: list[dict[str, Any]] = []
        for extracted in results:
            if extracted is None:
                continue
            items.append({
                "source_id": extracted.source_id,
                "passage_id": extracted.passage_id,
                **extracted.evidence.model_dump(),
            })
        return items

    def _abstention_record(
        self,
        *,
        market_id: str,
        specification: ResolutionSpecification,
        queries: list[str],
        stored_passages: list[RetrievedPassage],
        evidence_items: list[dict[str, Any]],
        reason: str,
    ) -> dict[str, Any]:
        """Build the standard record for a pre-resolution abstention."""
        return {
            "market_id": market_id,
            "specification": specification.model_dump(),
            "queries": queries,
            "stored_passages": [asdict(p) for p in stored_passages],
            "evidence": evidence_items,
            "rationale_claims": [],
            "citation_audit": {
                "verified": True,
                "errors": [],
                "cited_passage_ids": [],
                "cited_source_ids": [],
            },
            "resolution": {
                "outcome": "ABSTAIN",
                "confidence": 0.0,
                "evidence_sufficient": False,
                "supporting_source_ids": [],
                "contradicting_source_ids": [],
                "temporal_conditions_satisfied": False,
                "abstain_reason": reason,
            },
        }

    def _record_without_usable_evidence(
        self,
        *,
        market_id: str,
        specification: ResolutionSpecification,
        queries: list[str],
        queries_executed: list[str],
        stored_passages: list[RetrievedPassage],
        evidence_items: list[dict[str, Any]],
        reason: str,
    ) -> dict[str, Any]:
        if _no_by_default_is_applicable(specification):
            return _default_no_record(
                market_id=market_id,
                specification=specification,
                queries=queries,
                queries_executed=queries_executed,
                stored_passages=stored_passages,
                evidence_items=evidence_items,
            )

        record = self._abstention_record(
            market_id=market_id,
            specification=specification,
            queries=queries,
            stored_passages=stored_passages,
            evidence_items=evidence_items,
            reason=reason,
        )
        record["queries_executed"] = queries_executed
        return record

    def run(self, market: dict[str, Any]) -> dict[str, Any]:

        market_id = str(market["market_id"])
        if self.require_cutoff:
            evidence_cutoff = (
                market.get("evidence_cutoff")
                or market.get("resolved_at")
                or market.get("closed_at")
            )
            if not evidence_cutoff:
                raise ValueError(f"Market {market_id} has no fixed evidence cutoff")
        else:
            evidence_cutoff = None  # source time is not restricted

        # =============================================================
        # 1. RULE PARSER
        # =============================================================

        market_started = time.monotonic()
        stage_started = time.monotonic()
        parsed = self._cached_model("parse", self.rule_parser,
            {"question":market["question"],"rules":market["rules"],"outcomes":market["outcomes"]},
            lambda r: r.specification.model_dump(mode="json"),
            lambda r: dspy.Prediction(specification=ResolutionSpecification.model_validate(r)))

        _log_stage(market_id, "rule parser", stage_started, parsed)
        specification = parsed.specification

        if not isinstance(specification, ResolutionSpecification):
            specification = ResolutionSpecification.model_validate(
                specification
            )

        _apply_market_metadata(specification, market)

        # =============================================================
        # 2. QUERY GENERATOR
        # =============================================================

        def generated_queries():
            stage_started = time.monotonic()
            prediction = self._cached_model("queries", self.query_generator,
                {"question":market["question"],"specification":specification},
                lambda r: list(r.queries), lambda r: dspy.Prediction(queries=r))
            _log_stage(market_id, "query generator", stage_started, prediction)
            return _merge_query_plan(
                deterministic_queries(market, specification),
                list(prediction.queries),
                specification,
                market["question"],
            )

        if self.deterministic_query_mode:
            queries = _merge_query_plan(
                deterministic_queries(market, specification), [], specification,
                market["question"],
            )
        else:
            queries = generated_queries()
        fallback_pending = self.deterministic_query_mode
        if fallback_pending:
            print(f"[{market_id}] deterministic initial queries: {queries}", flush=True)

        # =============================================================
        # 3. CONTROLLED RETRIEVAL
        # =============================================================

        stored_passages: list[RetrievedPassage] = []
        seen_passage_ids: set[str] = set()
        extracted_source_ids: set[str] = set()
        source_type_by_passage: dict[str, str | None] = {}
        host_by_passage: dict[str, str] = {}
        evidence_items: list[dict[str, Any]] = []
        decisive_items: list[dict[str, Any]] = []
        queries_executed: list[str] = []

        # Queries run in priority order. After each one, its passages are
        # extracted and checked; the first decisive evidence ends the loop,
        # so remaining queries (and their web searches) never run.
        run_started = time.monotonic()

        query_index = 0
        while query_index < len(queries) or fallback_pending:
            if query_index == len(queries):
                fallback_pending = False
                if decisive_items:
                    break
                try:
                    existing = {q.casefold().strip() for q in queries}
                    queries.extend(q for q in generated_queries() if q.casefold().strip() not in existing)
                except Exception as exc:
                    print(f"[{market_id}] query fallback failed: {exc}", flush=True)
                if query_index == len(queries):
                    break
            query = queries[query_index]
            query_index += 1
            print(
                f"[query {len(queries_executed) + 1}/{len(queries)}] "
                f"t={time.monotonic() - run_started:.1f}s start: {query!r}",
                flush=True,
            )

            retrieval_inputs = dict(query=query, designated_source=specification.designated_source,
                start_time=specification.start_time, deadline=specification.deadline,
                timezone=specification.timezone, evidence_cutoff=evidence_cutoff, top_k=self.top_k_per_query)
            # Frozen retrieval is deliberately separate from model caching: a replay
            # does not reconstruct the original candidate-level audit database.
            replay = self.stage_cache is not None and env_flag("ORACLE_CACHE_RETRIEVAL", False)
            retrieval_key = None
            cached_passages = None
            if replay:
                attrs = ("search_provider","searxng_url","official_domains","enforce_cutoff","allow_live_fallback",
                         "require_known_channel","max_candidates","fetch_workers","query_budget_s","passage_chars")
                policy = Path(__file__).resolve().parents[2] / "data/policy/domain_blocklist.json"
                retrieval_key = {"inputs":retrieval_inputs,"market_id":market_id,"class":type(self.retriever).__qualname__,
                    "settings":{k:sorted(v) if isinstance(v,set) else v for k in attrs if (v:=getattr(self.retriever,k,None)) is not None},
                    "policy":sha256(policy.read_bytes()).hexdigest() if policy.exists() else None}
                cached_passages = self.stage_cache.get("retrieval", retrieval_key, ttl=int(os.getenv("ORACLE_RETRIEVAL_CACHE_TTL", "86400")))
            if cached_passages is not None:
                passages = [RetrievedPassage(**p) for p in cached_passages["passages"]]
                print(f"[cache] hit retrieval; original audit={cached_passages['audit']}", flush=True)
            else:
                passages = self.retriever.retrieve(**retrieval_inputs)
                if replay and passages:
                    self.stage_cache.put("retrieval", retrieval_key, {"passages":[asdict(p) for p in passages],
                        "audit":str(getattr(getattr(self.retriever,"audit_store",None),"path","unknown"))})
            queries_executed.append(query)

            new_passages: list[RetrievedPassage] = []

            for passage in passages:

                if not isinstance(passage, RetrievedPassage):
                    raise TypeError(
                        "Retriever must return RetrievedPassage objects."
                    )

                if not passage.source_id:
                    raise ValueError(
                        "Retrieved passage missing source_id."
                    )

                if not passage.passage_id:
                    raise ValueError(
                        "Retrieved passage missing passage_id."
                    )

                if not passage.text.strip():
                    continue

                if passage.passage_id in seen_passage_ids:
                    continue

                seen_passage_ids.add(passage.passage_id)
                stored_passages.append(passage)
                source_type_by_passage[passage.passage_id] = passage.source_type
                host_by_passage[passage.passage_id] = (
                    urlparse(passage.url or "").hostname or "?"
                )
                new_passages.append(passage)

            # Extract only sources not already examined by an earlier query.
            fresh = [
                p for p in new_passages
                if p.source_id not in extracted_source_ids
            ]
            batch = self._select_for_extraction(specification, fresh)
            extracted_source_ids.update(p.source_id for p in batch)
            decisive_items = self._extract_until_decisive(
                specification, batch, evidence_items, source_type_by_passage
            )

            print(
                f"[query {len(queries_executed)}/{len(queries)}] "
                f"t={time.monotonic() - run_started:.1f}s done: "
                f"{len(new_passages)} new passages, {len(evidence_items)} relevant evidence total",
                flush=True,
            )

            if self.early_stop:
                if decisive_items:
                    print(
                        f"[early-stop] decisive evidence after query "
                        f"{len(queries_executed)}/{len(queries)}: {query!r}",
                        flush=True,
                    )
                    break
                # Not decisive yet: log which gate blocked each item.
                self._find_decisive(
                    evidence_items, specification, source_type_by_passage,
                    explain=True, host_by_passage=host_by_passage,
                )

        # No retrieved passages: apply the configured occurrence-market default.
        if not stored_passages:
            return self._record_without_usable_evidence(
                market_id=market_id,
                specification=specification,
                queries=queries,
                queries_executed=queries_executed,
                stored_passages=[],
                evidence_items=[],
                reason="Controlled retrieval returned no usable passages.",
            )

        # =============================================================
        # 4. EVIDENCE EXTRACTION
        # =============================================================
        # (Extraction already ran per query inside the retrieval loop.)

        # =============================================================
        # 4b. TEMPORAL / EVENT-IDENTITY FILTER
        # =============================================================
        # Only evidence about the same dated event instance may reach the
        # resolver. The full evidence_items list (including rejected items
        # and their event_date / temporal_relevance) stays in the audit
        # record.

        usable_evidence = [
            item for item in evidence_items
            if _is_usable_evidence(item, specification)
        ]

        if _no_by_default_is_applicable(specification):
            yes_outcome = next(
                outcome for outcome in specification.outcomes
                if outcome.strip().casefold() == "yes"
            )
            if not _supports_outcome(usable_evidence, yes_outcome):
                return _default_no_record(
                    market_id=market_id,
                    specification=specification,
                    queries=queries,
                    stored_passages=stored_passages,
                    evidence_items=evidence_items,
                    queries_executed=queries_executed,
                )

        if not usable_evidence:
            reason = (
                "Retrieved passages did not establish the evidence required "
                "by the resolution specification."
                if not evidence_items
                else "Relevant passages could not be tied to the market's "
                "event date (date mismatch or unverifiable)."
            )
            return self._record_without_usable_evidence(
                market_id=market_id,
                specification=specification,
                queries=queries,
                queries_executed=queries_executed,
                stored_passages=stored_passages,
                evidence_items=evidence_items,
                reason=reason,
            )


        # =============================================================
        # 5. RESOLUTION
        # =============================================================

        def resolve_with(module, stage, items):
            started = time.monotonic()
            result = self._cached_model(stage, module,
                {"question":market["question"],"specification":specification,"evidence_items":items},
                lambda r:r.decision.model_dump(mode="json"),
                lambda r:dspy.Prediction(decision=ResolutionDecision.model_validate(r)))
            _log_stage(market_id, stage, started, result)
            return result.decision

        route = "reasoning"
        decision = None
        if self.adaptive_resolution:
            decision = direct_score_decision(market, specification, usable_evidence, stored_passages)
            if decision is not None:
                route = "deterministic"
            if decision is None:
                decision = direct_temperature_range_decision(
                    specification, usable_evidence, stored_passages
                )
                if decision is not None:
                    route = "deterministic"
            # Fast path requires independent host agreement, decisive evidence,
            # no unresolved exceptions, and no usable contradictory evidence.
            agreeing = self._find_decisive(usable_evidence, specification, source_type_by_passage)
            hosts = {host_by_passage.get(i["passage_id"], "?").removeprefix("www.") for i in agreeing} - {"?", ""}
            if (decision is None and self.fast_resolver is not None and len(hosts)>=2
                and not specification.exceptions and all(i.get("stance") != "contradicts" for i in usable_evidence)):
                try:
                    candidate = resolve_with(self.fast_resolver,"fast resolver", usable_evidence)
                    checked, audit = self.citation_verifier.verify(specification=specification, stored_passages=stored_passages, decision=candidate, evidence_items=usable_evidence)
                    expected = agreeing[0]["outcome_relevance"][0]
                    permitted = {i["passage_id"] for i in agreeing}
                    cited = set(audit["cited_passage_ids"])
                    if (audit["verified"] and checked.outcome == expected and checked.confidence >= 0.8
                        and cited and cited <= permitted and len({host_by_passage.get(pid,"?").removeprefix("www.") for pid in cited}) >= 2):
                        decision = checked
                        route = "fast"
                except Exception as exc:
                    print(f"[{market_id}] fast resolver failed; escalating: {exc}", flush=True)
        if decision is None:
            # Do not hide conflicting/qualified evidence when escalating.
            decision = resolve_with(self.resolver,"resolver", usable_evidence if self.adaptive_resolution else (decisive_items or usable_evidence))
        print(f"[{market_id}] resolution route: {route}", flush=True)

        # =============================================================
        # 6. CITATION VERIFICATION
        # =============================================================

        verified_decision, citation_audit = (
            self.citation_verifier.verify(
                specification=specification,
                stored_passages=stored_passages,
                decision=decision,
                evidence_items=usable_evidence,
            )
        )
        if verified_decision.outcome != "ABSTAIN" and route != "deterministic":
            # The resolver's raw 1.0 scores are not calibrated probabilities.
            verified_decision.confidence = min(verified_decision.confidence, 0.80)

        final_resolution = {
            field: getattr(verified_decision, field)
            for field in FINAL_RESOLUTION_FIELDS
        }

        print(f"[{market_id}] total: {time.monotonic() - market_started:.1f}s", flush=True)
        return {
            "market_id": market_id,
            "specification": specification.model_dump(),
            "queries": queries,
            "stored_passages": [
                asdict(passage)
                for passage in stored_passages
            ],
            "evidence": evidence_items,
            "rationale_claims": [
                claim.model_dump()
                for claim in verified_decision.rationale_claims
            ],
            "citation_audit": citation_audit,
            "queries_executed": queries_executed,
            "resolution_route": route,
            "early_stop": {
                "triggered": bool(decisive_items),
                "decisive_passage_ids": [i["passage_id"] for i in decisive_items],
                "decisive_source_ids": sorted({i["source_id"] for i in decisive_items}),
            },
            "resolution": final_resolution,
        }


# =====================================================================
# CONTROLLED RETRIEVER ADAPTER TEMPLATE
# =====================================================================

class YourControlledRetriever:
    """Replace this body with your existing controlled retrieval.

    The rest of the oracle does not need to change.

    Example:

        raw_results = controlled_search(query, top_k=top_k)

        return [
            RetrievedPassage(
                source_id=result["source_id"],
                passage_id=result["passage_id"],
                text=result["text"],
                title=result.get("title"),
                url=result.get("url"),
                published_at=result.get("published_at"),
                retrieved_at=result.get("retrieved_at"),
                source_type=result.get("source_type"),
            )
            for result in raw_results
        ]
    """

    def retrieve(
        self,
        *,
        query: str,
        designated_source: str | None,
        start_time: str | None,
        deadline: str | None,
        timezone: str | None,
        evidence_cutoff: str | None,
        top_k: int,
    ) -> list[RetrievedPassage]:

        raise NotImplementedError(
            "Connect this method to your controlled retrieval."
        )



# =====================================================================
# EXAMPLE
# =====================================================================

if __name__ == "__main__":

    print(
        "Evidence-grounded oracle loaded successfully.\n"
        "Next: connect YourControlledRetriever.retrieve() to your "
        "existing controlled retrieval implementation."
    )
