"""DSPy module for per-channel market resolution.

Each node (news, social, documents) independently resolves the market
using its retrieved evidence passages.
"""

from __future__ import annotations

from typing import Literal

import dspy
from pydantic import BaseModel, ConfigDict, Field


class NodeResolution(BaseModel):
    """Resolution output from a single node."""
    model_config = ConfigDict(extra="forbid")

    selected_outcome: str = Field(description="Exact outcome string from the market's allowed outcomes")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the selected outcome")
    rationale: str = Field(description="Reasoning grounded in cited evidence passages")
    citations: list[str] = Field(default_factory=list, description="evidence_ids from retrieved passages that support the rationale")
    knowledge_basis: Literal["retrieved_evidence", "logical_inference"] = Field(
        description="Whether resolution is based on retrieved evidence or logical inference from rules"
    )


class ResolveWithEvidence(dspy.Signature):
    """Resolve a prediction market using ONLY the provided evidence passages.

    You are an oracle node resolving a market using evidence from a specific source type.
    Cite evidence_ids in your rationale. Do not use external knowledge.
    If evidence is insufficient, select the most likely outcome but set confidence appropriately.
    """
    question: str = dspy.InputField(desc="Exact prediction-market question")
    rules: str = dspy.InputField(desc="Complete market resolution rules")
    outcomes: list[str] = dspy.InputField(desc="Exact allowed market outcomes in order")
    evidence_passages: list[dict] = dspy.InputField(
        desc="List of {evidence_id, passage, url, channel, source_type} from retrieved sources"
    )
    resolution: NodeResolution = dspy.OutputField(desc="Structured resolution with rationale and citations")


class NodeResolver(dspy.Module):
    """One instance per channel (news, social, documents).

    Uses DSPy ReAct to search for evidence and reason about the market resolution.
    """

    def __init__(self, retriever, channel: str):
        self.channel = channel
        self.retriever = retriever
        self.tools = retriever.tools_for(channel)  # [search, fetch_page]
        self.resolve = dspy.ReAct(ResolveWithEvidence, tools=self.tools)

    def forward(self, question: str, rules: str, outcomes: list[str]):
        """Resolve the market using this node's evidence source.

        Returns a dspy.Prediction with resolution: NodeResolution
        """
        # ReAct uses its tool trajectory for newly retrieved evidence. Supplying
        # the signature field explicitly is required even before the first tool call.
        result = self.resolve(
            question=question, rules=rules, outcomes=outcomes, evidence_passages=[]
        )
        resolution = result.resolution
        if not isinstance(resolution, NodeResolution):
            resolution = NodeResolution.model_validate(resolution)
        if resolution.selected_outcome not in outcomes:
            raise ValueError(
                f"{self.channel} node selected an outcome outside the market options: "
                f"{resolution.selected_outcome!r}"
            )
        return dspy.Prediction(resolution=resolution)


class MultiNodeResolver(dspy.Module):
    """Orchestrates three node resolvers (news, social, documents)."""

    def __init__(self, retriever):
        self.news_resolver = NodeResolver(retriever, "news")
        self.social_resolver = NodeResolver(retriever, "social")
        self.documents_resolver = NodeResolver(retriever, "documents")

    def forward(self, question: str, rules: str, outcomes: list[str]):
        """Run all three nodes and return their resolutions."""
        news_result = self.news_resolver(question=question, rules=rules, outcomes=outcomes)
        social_result = self.social_resolver(question=question, rules=rules, outcomes=outcomes)
        documents_result = self.documents_resolver(question=question, rules=rules, outcomes=outcomes)

        return dspy.Prediction(
            news=news_result.resolution,
            social=social_result.resolution,
            documents=documents_result.resolution
        )


def resolve_with_prefetched_evidence(
    question: str,
    rules: str,
    outcomes: list[str],
    evidence_passages: list[dict],
    channel: str
) -> NodeResolution:
    """Alternative: resolve using pre-fetched evidence without ReAct.

    Useful when evidence is already gathered and you want a single LLM call.
    """
    signature = ResolveWithEvidence
    predict = dspy.Predict(signature)
    return predict(
        question=question,
        rules=rules,
        outcomes=outcomes,
        evidence_passages=evidence_passages
    ).resolution
