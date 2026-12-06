"""Weighted aggregation of multi-node resolutions.

Combines resolutions from news, social, and documents nodes
using weights based on market topic and task type.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal, Optional

from .node_resolver import NodeResolution


@dataclass
class AggregatedResult:
    """Result of weighted aggregation."""
    final_outcome: str
    confidence: float
    node_votes: dict[str, str]  # channel -> selected_outcome
    node_confidences: dict[str, float]  # channel -> confidence
    disagreement_score: float  # 0.0 = full agreement, 1.0 = max disagreement
    weights_used: dict[str, float]  # channel -> weight


# Default weights by (topic, task_type)
# These are heuristic starting points; optimize on dev set
DEFAULT_WEIGHTS = {
    ("sports", "event_result"):     {"news": 0.2, "social": 0.1, "documents": 0.7},
    ("crypto", "numerical_threshold"): {"news": 0.3, "social": 0.3, "documents": 0.4},
    ("crypto", "event_result"):     {"news": 0.3, "social": 0.3, "documents": 0.4},
    ("politics", "event_result"):   {"news": 0.6, "social": 0.2, "documents": 0.2},
    ("politics", "temporal_event"): {"news": 0.6, "social": 0.2, "documents": 0.2},
    ("culture", "event_result"):    {"news": 0.5, "social": 0.2, "documents": 0.3},
    ("economics", "numerical_threshold"): {"news": 0.3, "social": 0.1, "documents": 0.6},
    ("economics", "event_result"):  {"news": 0.4, "social": 0.1, "documents": 0.5},
    ("weather", "numerical_threshold"): {"news": 0.2, "social": 0.1, "documents": 0.7},
    ("science_technology", "event_result"): {"news": 0.4, "social": 0.2, "documents": 0.4},
    # Default fallback
    ("*", "*"):                     {"news": 0.4, "social": 0.2, "documents": 0.4},
}


class WeightedAggregator:
    """Aggregate multi-node resolutions using topic/task-type weights."""

    def __init__(self, weights: Optional[dict] = None):
        self.weights = weights or DEFAULT_WEIGHTS

    def get_weights(self, topic: str, task_type: str) -> dict[str, float]:
        """Get weights for a specific market type."""
        # Try exact match
        key = (topic, task_type)
        if key in self.weights:
            return self.weights[key]
        # Try topic-only match
        key = (topic, "*")
        if key in self.weights:
            return self.weights[key]
        # Try task-only match
        key = ("*", task_type)
        if key in self.weights:
            return self.weights[key]
        # Fallback
        return self.weights[("*", "*")]

    def aggregate(
        self,
        node_resolutions: dict[str, NodeResolution],
        topic: str,
        task_type: str
    ) -> AggregatedResult:
        """Aggregate node resolutions into final outcome.

        Args:
            node_resolutions: Dict of channel -> NodeResolution
            topic: Market topic_suggested (sports, crypto, politics, etc.)
            task_type: Market resolution_task_suggested (event_result, numerical_threshold, etc.)

        Returns:
            AggregatedResult with final outcome and metrics
        """
        configured_weights = self.get_weights(topic, task_type)
        active_resolutions = {
            channel: resolution
            for channel, resolution in node_resolutions.items()
            if resolution.selected_outcome.strip()
        }
        if not active_resolutions:
            return AggregatedResult("", 0.0, {}, {}, 0.0, {})
        weights = configured_weights

        # Normalize weights for channels that have resolutions
        available_channels = [c for c in active_resolutions if c in weights]
        if not available_channels:
            # Fallback: equal weights
            weights = {c: 1.0 / len(active_resolutions) for c in active_resolutions}
        else:
            weights = {c: weights[c] for c in available_channels}
            total = sum(weights.values())
            if total > 0:
                weights = {c: w / total for c, w in weights.items()}

        # Weighted vote on outcome
        outcome_scores = Counter()

        node_votes = {}
        node_confidences = {}

        for channel, resolution in active_resolutions.items():
            if channel not in weights:
                continue
            w = weights[channel]
            outcome_scores[resolution.selected_outcome] += w * resolution.confidence
            node_votes[channel] = resolution.selected_outcome
            node_confidences[channel] = resolution.confidence

        # Select outcome with highest weighted score
        if outcome_scores:
            final_outcome = outcome_scores.most_common(1)[0][0]
        else:
            final_outcome = ""

        # Confidence is weighted support for the winning outcome. Averaging all
        # node confidences would hide disagreement between different outcomes.
        final_confidence = outcome_scores.get(final_outcome, 0.0)

        # Compute disagreement score (entropy of votes)
        disagreement = self._compute_disagreement(node_votes, weights)

        return AggregatedResult(
            final_outcome=final_outcome,
            confidence=final_confidence,
            node_votes=node_votes,
            node_confidences=node_confidences,
            disagreement_score=disagreement,
            weights_used=weights
        )

    def _compute_disagreement(
        self,
        node_votes: dict[str, str],
        weights: dict[str, float]
    ) -> float:
        """Compute disagreement score (0.0 = full agreement, 1.0 = max disagreement)."""
        if len(node_votes) <= 1:
            return 0.0

        # Weighted outcome distribution
        outcome_weights = Counter()
        for channel, outcome in node_votes.items():
            outcome_weights[outcome] += weights.get(channel, 0)

        total = sum(outcome_weights.values())
        if total == 0:
            return 0.0

        # Normalized entropy
        import math
        entropy = 0.0
        for weight in outcome_weights.values():
            p = weight / total
            if p > 0:
                entropy -= p * math.log2(p)

        # Max entropy for n outcomes is log2(n)
        max_entropy = math.log2(len(outcome_weights))
        if max_entropy == 0:
            return 0.0

        return entropy / max_entropy

    def load_weights_from_file(self, filepath: str) -> None:
        """Load weights from TOML file."""
        import tomllib
        with open(filepath, "rb") as f:
            data = tomllib.load(f)
        # Convert nested dict to tuple keys
        self.weights = {}
        for topic, tasks in data.items():
            for task, channels in tasks.items():
                self.weights[(topic, task)] = channels

    def save_weights_to_file(self, filepath: str) -> None:
        """Save weights to TOML file."""
        import tomli_w
        # Convert tuple keys to nested dict
        data = {}
        for (topic, task), channels in self.weights.items():
            if topic not in data:
                data[topic] = {}
            data[topic][task] = channels
        with open(filepath, "wb") as f:
            tomli_w.dump(data, f)


def optimize_weights_on_dev(
    predictions: list[dict],
    labels: list[dict],
    initial_weights: dict = None
) -> dict:
    """Optimize aggregation weights on development set.

    Args:
        predictions: List of {market_id, topic, task_type, node_resolutions, aggregated_outcome}
        labels: List of {market_id, benchmark_outcome}
        initial_weights: Starting weights dict

    Returns:
        Optimized weights dict
    """
    # TODO: Implement grid search or gradient-based optimization
    # For now, return initial weights or defaults
    return initial_weights or DEFAULT_WEIGHTS
