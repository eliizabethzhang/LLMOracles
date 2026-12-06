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
import re
import time
from urllib.parse import urlparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional, Protocol

import dspy
from pydantic import BaseModel, ConfigDict, Field, field_validator

from polymarket_oracle.rule_parser import RuleParser, ResolutionSpecification

from dateutil import parser as dtparser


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
    def __init__(self) -> None:
        super().__init__()
        self.generate = dspy.ChainOfThought(GenerateEvidenceQueries)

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

    evidence: LLMEvidence = dspy.OutputField()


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

        llm_evidence = prediction.evidence
        if not isinstance(llm_evidence, LLMEvidence):
            llm_evidence = LLMEvidence.model_validate(llm_evidence)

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

        if evidence.relevant and specification.task_type == "event_result":
            # Code-verified date: small models often leave event_date null even
            # when the title states it. If the passage itself mentions the
            # target date, fill it in. A model-reported date that DISAGREES
            # is left alone and caught by _event_date_matches below.
            target = _spec_target_date(specification)
            if (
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

            match = _event_date_matches(evidence.event_date, specification)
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

    @field_validator("passage_ids")
    @classmethod
    def require_citations(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError(
                "every rationale claim must cite at least one passage"
            )
        return value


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
        self.resolve = dspy.ChainOfThought(ResolveMarket)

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
            rationale_claims=decision.rationale_claims,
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
    temporal = item["temporal_relevance"]

    if temporal == "violated":
        return False

    if temporal == "unclear" and specification.task_type == "event_result":
        return False

    return True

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
        min_term_coverage: float = 0.4,
        require_cutoff: bool = True,
    ) -> None:
        self.require_cutoff = require_cutoff
        self.min_term_coverage = min_term_coverage
        self.drain_in_flight = drain_in_flight
        self.debug_early_stop = debug_early_stop
        self.early_stop = early_stop
        self.min_decisive_sources = min_decisive_sources
        self.extract_workers = extract_workers
        self.max_extract = max_extract
        self.rule_parser = RuleParser()
        self.query_generator = QueryGenerator()
        self.retriever = retriever
        self.evidence_extractor = EvidenceExtractor(
            use_gate=relevance_gate, verbose=debug_gate
        )
        self.resolver = Resolver()
        self.citation_verifier = CitationVerifier()
        self.top_k_per_query = top_k_per_query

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
            text = p.text.lower()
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
        candidates = [
            p for p in best.values()
            if score(p) > 0 and coverage(p) >= min_cov
        ]

        channel_bonus = {
            "official_primary": 3,
            "specialized": 2,
            "independent_reporting": 1,
        }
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
        print(
            f"[select] {len(ranked)}/{len(passages)} sources kept "
            f"(one passage per source; term coverage >= {min_cov:.0%}; {date_note})",
            flush=True,
        )
        return ranked[: self.max_extract]

    def _extract_one(
        self,
        specification: ResolutionSpecification,
        passage: RetrievedPassage,
    ):
        """One extraction call with timing and token accounting."""
        started = time.monotonic()
        try:
            result = self.evidence_extractor(
                specification=specification, passage=passage
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[extract] FAILED {passage.passage_id[:12]} after "
                f"{time.monotonic() - started:.1f}s: {exc}",
                flush=True,
            )
            return None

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
                f"event_date={ev.event_date!r} claim={ev.factual_claim!r}",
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
                    if extracted is None or not extracted.evidence.relevant:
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
            if extracted is None or not extracted.evidence.relevant:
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

        parsed = self.rule_parser(
            question=market["question"],
            rules=market["rules"],
            outcomes=market["outcomes"],
        )

        specification = parsed.specification

        if not isinstance(specification, ResolutionSpecification):
            specification = ResolutionSpecification.model_validate(
                specification
            )

        # =============================================================
        # 2. QUERY GENERATOR
        # =============================================================

        query_prediction = self.query_generator(
            question=market["question"],
            specification=specification,
        )

        queries = query_prediction.queries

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

        for query in queries:

            print(
                f"[query {len(queries_executed) + 1}/{len(queries)}] "
                f"t={time.monotonic() - run_started:.1f}s start: {query!r}",
                flush=True,
            )

            passages = self.retriever.retrieve(
                query=query,
                designated_source=specification.designated_source,
                start_time=specification.start_time,
                deadline=specification.deadline,
                timezone=specification.timezone,
                evidence_cutoff=evidence_cutoff,
                top_k=self.top_k_per_query,
            )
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

        # No evidence -> immediate abstention.
        if not stored_passages:

            final_resolution = {
                "outcome": "ABSTAIN",
                "confidence": 0.0,
                "evidence_sufficient": False,
                "supporting_source_ids": [],
                "contradicting_source_ids": [],
                "temporal_conditions_satisfied": False,
                "abstain_reason": (
                    "Controlled retrieval returned no usable passages."
                ),
            }

            return {
                "market_id": market_id,
                "specification": specification.model_dump(),
                "queries": queries,
                "stored_passages": [],
                "evidence": [],
                "rationale_claims": [],
                "citation_audit": {
                    "verified": True,
                    "errors": [],
                    "cited_passage_ids": [],
                    "cited_source_ids": [],
                },
                "resolution": final_resolution,
            }

        # =============================================================
        # 4. EVIDENCE EXTRACTION
        # =============================================================
        # (Extraction already ran per query inside the retrieval loop.)

        # Retrieved text existed, but nothing in it was rule-relevant.
        if not evidence_items:
            return self._abstention_record(
                market_id=market_id,
                specification=specification,
                queries=queries,
                stored_passages=stored_passages,
                evidence_items=[],
                reason=(
                    "Retrieved passages did not establish the evidence "
                    "required by the resolution specification."
                ),
            )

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

        if not usable_evidence:
            return self._abstention_record(
                market_id=market_id,
                specification=specification,
                queries=queries,
                stored_passages=stored_passages,
                evidence_items=evidence_items,
                reason=(
                    "Relevant passages were found, but none could be tied "
                    "to the specific event date in the market "
                    "(date mismatch or unverifiable)."
                ),
            )


        # =============================================================
        # 5. RESOLUTION
        # =============================================================

        resolution_prediction = self.resolver(
            question=market["question"],
            specification=specification,
            evidence_items=decisive_items or usable_evidence,
        )

        decision = resolution_prediction.decision

        # =============================================================
        # 6. CITATION VERIFICATION
        # =============================================================

        verified_decision, citation_audit = (
            self.citation_verifier.verify(
                specification=specification,
                stored_passages=stored_passages,
                decision=decision,
            )
        )

        final_resolution = {
            field: getattr(verified_decision, field)
            for field in FINAL_RESOLUTION_FIELDS
        }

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

# =====================================================================
# EXAMPLE
# =====================================================================

if __name__ == "__main__":

    print(
        "Evidence-grounded oracle loaded successfully.\n"
        "Next: connect YourControlledRetriever.retrieve() to your "
        "existing controlled retrieval implementation."
    )