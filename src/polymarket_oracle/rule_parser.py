"""DSPy module that converts market prose into a resolution specification."""

from __future__ import annotations

from typing import Literal

import dspy
import logging
from copy import deepcopy
from pydantic import ValidationError


def is_output_error(exc):
    return isinstance(exc, (ValidationError, OutputValidationError)) or type(exc).__name__ == "AdapterParseError"


class OutputValidationError(ValueError):
    """Model output violates a required semantic invariant."""


def validated_prediction(predictor, validate, **inputs):
    """One repair attempt for malformed model output; do not retry transport errors."""
    for attempt in range(2):
        try:
            if attempt == 0:
                result = predictor(**inputs)
            else:
                # Different instructions and sampling config avoid replaying cached malformed output.
                # Use DSPy Predict.copy when available; ChainOfThought exposes .predict.
                target = getattr(predictor, "predict", predictor)
                repair = deepcopy(target)
                repair.signature = target.signature.with_instructions(
                    target.signature.instructions + "\nRepair attempt: output valid JSON matching every field type. "
                    "Use empty arrays for absent lists; preserve exact outcome labels and supplied citation IDs. "
                    "Do not invent missing evidence or temporal facts. Previous validation error: " + error_hint
                )
                result = repair(**inputs, config={"temperature": 0.2, "rollout_id": 1})
            return validate(result)
        except Exception as exc:
            if not is_output_error(exc) or attempt:
                raise
            error_hint = (str(exc).split("LM Response:")[0])[:600]
            logging.getLogger(__name__).warning("Malformed model output; attempting one repair (%s)", type(exc).__name__)


def normalize_string_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return value
from pydantic import BaseModel, ConfigDict, Field, field_validator


TaskType = Literal[
    "event_result",
    "temporal_event",
    "numerical_threshold",
    "count_or_statement",
]


class ResolutionSpecification(BaseModel):
    """Operational interpretation of a prediction market's written rules."""

    model_config = ConfigDict(extra="forbid")

    event: str = Field(description="The real-world event or measurement being resolved.")
    resolution_condition: str = Field(
        description="Necessary and sufficient condition mapping the event to the listed outcomes."
    )
    outcomes: list[str] = Field(description="Exact outcome strings supplied with the market.")
    threshold: str | int | float | None = Field(
        default=None,
        description="Exact numeric threshold, interval, or comparison boundary; null if none.",
    )
    start_time: str | None = Field(
        default=None,
        description="Rule-stated start expression, normalized to ISO 8601 when fully specified; otherwise null.",
    )
    deadline: str | None = Field(
        default=None,
        description="Rule-stated deadline expression, normalized to ISO 8601 when fully specified; otherwise null.",
    )
    timezone: str | None = Field(
        default=None,
        description="Explicit timezone named in the rules, such as ET, UTC, or IRST; null if absent.",
    )
    exceptions: list[str] = Field(
        default_factory=list,
        description="Cancellation, postponement, tie, ambiguity, fallback, and exclusion rules.",
    )
    designated_source: str | None = Field(
        default=None,
        description="Source or source hierarchy explicitly designated by the rules; null if absent.",
    )
    required_evidence: list[str] = Field(
        default_factory=list,
        description="Facts or records that must be established to apply the resolution condition.",
    )
    task_type: TaskType = Field(description="Single operational resolution-task class.")

    @field_validator("event", "resolution_condition")
    @classmethod
    def require_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be empty")
        return cleaned

    @field_validator("outcomes")
    @classmethod
    def require_distinct_outcomes(cls, value: list[str]) -> list[str]:
        if len(value) < 2:
            raise ValueError("at least two outcomes are required")
        if any(not item.strip() for item in value):
            raise ValueError("outcomes cannot be blank")
        if len(set(value)) != len(value):
            raise ValueError("outcomes must be distinct")
        return value

    @field_validator("exceptions", "required_evidence", mode="before")
    @classmethod
    def normalize_lists(cls, value):
        return normalize_string_list(value)

    @field_validator("designated_source", mode="before")
    @classmethod
    def normalize_designated_source(cls, value):
        """Accept a source hierarchy emitted as a list and store it as text."""
        if isinstance(value, list):
            cleaned = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
            return "; ".join(cleaned) or None
        return value


class ParseMarketRules(dspy.Signature):
    """Parse market rules without resolving the market or using outcome labels.

    Preserve the supplied outcome strings exactly and in the supplied order.
    Extract only conditions stated or logically entailed by the question and rules.
    Do not infer an unstated timezone, source, threshold, date, or exception.

    Use task_type as follows:
    - event_result: winner, match, election, award, or other categorical result.
    - temporal_event: whether an event occurs within or by a stated time window.
    - numerical_threshold: comparison of a measured number, score, price, duration,
      percentage, or numeric range against a boundary.
    - count_or_statement: count of discrete acts/posts or whether specified words,
      announcements, or statements occur.

    For a yes/no event or announcement within a specified window, prefer temporal_event
    (unless the rule is a numeric threshold or count). Extract both window endpoints
    into start_time and deadline; preserve inclusive/exclusive rules in resolution_condition.
    For partial dates preserve the written date expression; never guess a year. Use a
    year supplied in reliable metadata only if consistent with the written rules.
    Output [] rather than null for exceptions and required_evidence. designated_source
    is a string or null. Outcomes must be the exact supplied array.

    required_evidence describes the evidence needed to decide the market; it must
    not claim that the evidence exists. Put unresolved rule ambiguity into
    exceptions as an explicit ambiguity note rather than inventing a value.
    """

    question: str = dspy.InputField(desc="Exact prediction-market question.")
    rules: str = dspy.InputField(desc="Complete market resolution rules.")
    outcomes: list[str] = dspy.InputField(desc="Exact allowed market outcomes in order.")
    specification: ResolutionSpecification = dspy.OutputField(
        desc="Structured operational resolution specification."
    )


class RuleParser(dspy.Module):
    """First-stage oracle module: question + rules + outcomes -> specification."""

    def __init__(self) -> None:
        super().__init__()
        self.parse = dspy.Predict(ParseMarketRules)

    def forward(self, question: str, rules: str, outcomes: list[str]):
        supplied_outcomes = list(outcomes)
        def validate(prediction):
            specification = ResolutionSpecification.model_validate(prediction.specification)
            if specification.outcomes != supplied_outcomes:
                raise OutputValidationError("Parser changed the supplied outcome strings or order.")
            return dspy.Prediction(specification=specification)
        return validated_prediction(self.parse, validate, question=question, rules=rules, outcomes=supplied_outcomes)
