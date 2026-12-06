"""Grounding metrics for verifying rationale is supported by evidence.

Implements CompleteAndGrounded and SemanticF1 metrics compatible with DSPy.
"""

from __future__ import annotations

import re
from typing import Optional


class CompleteAndGrounded:
    """Check if rationale claims are fully supported by cited evidence passages.

    For each claim in the rationale, verify it appears in or is directly
    supported by the cited evidence passages. Returns a score 0.0-1.0.
    """

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def __call__(self, prediction, evidence_passages: list[dict]) -> float:
        """Score how well the rationale is grounded in evidence.

        Args:
            prediction: NodeResolution with rationale and citations
            evidence_passages: List of {evidence_id, passage, url, channel, source_type}

        Returns:
            float: 0.0-1.0 score
        """
        rationale = getattr(prediction, "rationale", "")
        citations = getattr(prediction, "citations", [])

        if not rationale or not citations:
            return 0.0

        # Build citation lookup
        citation_map = {ep["evidence_id"]: ep["passage"] for ep in evidence_passages}

        # Extract claims from rationale (sentences)
        claims = self._extract_claims(rationale)
        if not claims:
            return 0.0

        # For each claim, check if supported by cited evidence
        supported = 0
        for claim in claims:
            if self._claim_supported(claim, citations, citation_map):
                supported += 1

        return supported / len(claims)

    def _extract_claims(self, text: str) -> list[str]:
        """Extract individual factual claims from rationale."""
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        # Filter out short fragments and keep substantive claims
        claims = [s.strip() for s in sentences if len(s.strip()) > 20]
        return claims

    def _claim_supported(
        self,
        claim: str,
        citations: list[str],
        citation_map: dict[str, str]
    ) -> bool:
        """Check if a claim is supported by any cited evidence."""
        claim_lower = claim.lower()
        claim_words = set(re.findall(r'\b\w{4,}\b', claim_lower))

        if not claim_words:
            return False

        for cite_id in citations:
            passage = citation_map.get(cite_id, "")
            if not passage:
                continue

            passage_lower = passage.lower()
            passage_words = set(re.findall(r'\b\w{4,}\b', passage_lower))

            # Check word overlap
            overlap = len(claim_words & passage_words)
            if overlap / max(len(claim_words), 1) > 0.5:
                return True

            # Check for key entities/numbers in claim appearing in passage
            claim_entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b|\b\d+(?:\.\d+)?\b', claim)
            for entity in claim_entities:
                if entity.lower() in passage_lower:
                    return True

        return False


class SemanticF1:
    """F1 score between rationale claims and evidence content using embeddings.

    Uses sentence-transformers to embed rationale sentences and evidence passages,
    then computes precision/recall of rationale claims vs evidence.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 similarity_threshold: float = 0.75):
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, prediction, evidence_passages: list[dict]) -> float:
        """Compute semantic F1 between rationale and evidence."""
        rationale = getattr(prediction, "rationale", "")
        citations = getattr(prediction, "citations", [])

        if not rationale or not citations or not evidence_passages:
            return 0.0

        # Get model
        model = self._get_model()

        # Extract claims from rationale
        claims = self._extract_claims(rationale)
        if not claims:
            return 0.0

        # Build cited passages
        citation_map = {ep["evidence_id"]: ep["passage"] for ep in evidence_passages}
        cited_passages = [citation_map[cid] for cid in citations if cid in citation_map]

        if not cited_passages:
            return 0.0

        # Embed claims and passages
        claim_embeddings = model.encode(claims, convert_to_tensor=True)
        passage_embeddings = model.encode(cited_passages, convert_to_tensor=True)

        # Compute similarity matrix
        import torch
        similarities = torch.mm(claim_embeddings, passage_embeddings.T)

        # For each claim, find max similarity to any passage
        max_sims = similarities.max(dim=1).values

        # Precision: fraction of claims with support above threshold
        supported = (max_sims >= self.similarity_threshold).sum().item()
        precision = supported / len(claims) if claims else 0.0

        # Recall: fraction of passages that support at least one claim
        passage_supported = (similarities >= self.similarity_threshold).any(dim=0).sum().item()
        recall = passage_supported / len(cited_passages) if cited_passages else 0.0

        # F1
        if precision + recall == 0:
            return 0.0
        f1 = 2 * precision * recall / (precision + recall)
        return float(f1)

    def _extract_claims(self, text: str) -> list[str]:
        """Extract individual factual claims from rationale."""
        sentences = re.split(r'[.!?]+', text)
        claims = [s.strip() for s in sentences if len(s.strip()) > 20]
        return claims


# Default metric instances for convenience
complete_and_grounded = CompleteAndGrounded(threshold=0.7)
semantic_f1 = SemanticF1(similarity_threshold=0.75)