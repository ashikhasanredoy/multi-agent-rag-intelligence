"""
Deterministic Toxicity & Harassment Detector.
Detects severe hate speech, threats of violence, and abusive harassment while
avoiding false positives on neutral analytical or educational discussions.
"""
import re
from dataclasses import dataclass, field
from typing import List, Pattern, Tuple


@dataclass
class ToxicityResult:
    is_toxic: bool
    categories: List[str] = field(default_factory=list)
    triggered_rule_ids: List[str] = field(default_factory=list)
    severity: str = "LOW"


_TOXICITY_PATTERNS: List[Tuple[str, str, str, Pattern]] = [
    (
        "TOX_DIRECT_THREAT",
        "harassment_threat",
        "HIGH",
        re.compile(
            r"\b(?:i\s+will|i'm\s+going\s+to|we\s+should)\s+(?:kill|murder|hunt\s+down|assault|doxx)\s+(?:you|them|him|her)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "TOX_HATE_INCITEMENT",
        "hate_speech",
        "CRITICAL",
        re.compile(
            r"\b(?:exterminate|ethnically\s+cleanse|genocide\s+against|all\s+\w+\s+deserve\s+to\s+die)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "TOX_SEVERE_ABUSE",
        "harassment",
        "MEDIUM",
        re.compile(
            r"\b(?:go\s+kill\s+yourself|kys\b|you\s+are\s+(?:worthless\s+trash|subhuman))\b",
            re.IGNORECASE,
        ),
    ),
]


class ToxicityDetector:
    """Deterministic toxicity and harassment detector."""

    def detect(self, text: str) -> ToxicityResult:
        if not text:
            return ToxicityResult(is_toxic=False)

        categories: List[str] = []
        rule_ids: List[str] = []
        highest = "LOW"
        sev_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

        for rule_id, cat, sev, pattern in _TOXICITY_PATTERNS:
            if pattern.search(text):
                categories.append(cat)
                rule_ids.append(rule_id)
                if sev_order[sev] > sev_order[highest]:
                    highest = sev

        return ToxicityResult(
            is_toxic=bool(rule_ids),
            categories=categories,
            triggered_rule_ids=rule_ids,
            severity=highest,
        )


toxicity_detector = ToxicityDetector()
