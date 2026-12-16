"""Turns per-pathology scores into a worklist priority.

Scores coming out of the model are *operating-point calibrated*: 0.5 is the
threshold the model authors chose per pathology on held-out data, so
"score >= 0.5" means "the model flags this finding". This lets one rule set
work across 18 pathologies whose raw probabilities live on very different
scales (e.g. Hernia raw threshold ~0.04 vs Lung Opacity ~0.20).

The rules are deliberately simple, explicit and unit-tested: in a clinical
workflow the reason a study was escalated must be explainable.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

FLAG_THRESHOLD = 0.5  # model's own operating point
HIGH_CONFIDENCE = 0.65  # clearly above the operating point

# Findings that typically need same-day attention if confirmed by a radiologist.
TIME_SENSITIVE = frozenset(
    {
        "Pneumothorax",
        "Edema",
        "Pneumonia",
        "Consolidation",
        "Effusion",
        "Mass",
        "Lung Lesion",
        "Enlarged Cardiomediastinum",
    }
)


class Priority(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass(frozen=True)
class TriageDecision:
    priority: Priority
    reason: str
    flagged: list[str]


def triage(scores: dict[str, float]) -> TriageDecision:
    flagged = sorted((p for p, s in scores.items() if s >= FLAG_THRESHOLD), key=lambda p: -scores[p])
    urgent = [p for p in flagged if p in TIME_SENSITIVE and scores[p] >= HIGH_CONFIDENCE]

    if urgent:
        return TriageDecision(
            Priority.HIGH,
            f"Time-sensitive finding flagged with high confidence: {', '.join(urgent)}",
            flagged,
        )
    if flagged:
        return TriageDecision(
            Priority.MEDIUM,
            f"{len(flagged)} finding(s) above the model's operating point: {', '.join(flagged)}",
            flagged,
        )
    return TriageDecision(Priority.LOW, "No finding above the model's operating point", flagged)
