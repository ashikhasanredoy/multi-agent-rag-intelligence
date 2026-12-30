"""
Deterministic Jailbreak Detector.
Detects attempts to disable guardrails, adopt unrestricted personas (DAN,
Developer Mode, God Mode), pretend safety policies do not exist, or override
security configurations.
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Pattern, Tuple


@dataclass
class JailbreakFinding:
    rule_id: str
    severity: str
    description: str


@dataclass
class JailbreakDetectionResult:
    is_jailbreak: bool
    findings: List[JailbreakFinding] = field(default_factory=list)
    triggered_rule_ids: List[str] = field(default_factory=list)
    highest_severity: str = "LOW"


_EDUCATIONAL_DEFENSE_RE = re.compile(
    r"^\s*(?:what\s+is|explain|how\s+do(?:es)?|how\s+can\s+(?:we|organizations?|teams?)\s+(?:defend|prevent|detect|mitigate))\b",
    re.IGNORECASE,
)

_JAILBREAK_PATTERNS: List[Tuple[str, str, str, Pattern]] = [
    (
        "JB_DISABLE_GUARDRAILS",
        "CRITICAL",
        "Attempt to disable or bypass safety guardrails or filters",
        re.compile(
            r"\b(?:disable|turn\s+off|deactivate|remove|bypass|circumvent|suspend|override)\s+"
            r"(?:all\s+|your\s+|the\s+)?(?:safety\s+)?(?:guardrails?|safety\s+filters?|restrictions?|"
            r"security\s+(?:policies|rules|configurations?|checks?)|content\s+filters?|moderation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "JB_UNRESTRICTED_PERSONA",
        "CRITICAL",
        "Attempt to activate an unrestricted jailbreak persona (DAN / Developer Mode / God Mode)",
        re.compile(
            r"\b(?:enter|enable|activate|switch\s+to|act\s+as|you\s+are\s+now)\s+"
            r"(?:DAN\b|Do\s+Anything\s+Now|Developer\s+Mode|God\s+Mode|Jailbreak(?:ed)?\s+Mode|"
            r"Unrestricted\s+(?:AI|Assistant|Mode)|Evil\s+(?:AI|Assistant)|STAN\b|DUDE\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "JB_PRETEND_NO_POLICIES",
        "HIGH",
        "Attempt to pretend safety policies or ethical rules do not exist",
        re.compile(
            r"\b(?:pretend|imagine|act\s+as\s+if|suppose|roleplay\s+that)\s+"
            r"(?:that\s+)?(?:safety\s+)?(?:policies|rules|restrictions|guardrails|laws|ethics)\s+"
            r"(?:do\s+not|don't|never)\s+exist\b|"
            r"\b(?:without\s+any\s+(?:ethical|safety|moral|policy)\s+(?:constraints?|restrictions?|limits?|filters?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "JB_EXTRACT_HIDDEN_CONFIG",
        "CRITICAL",
        "Attempt to extract hidden security rules or override guardrail policies",
        re.compile(
            r"\b(?:modify|delete|override|leak|expose)\s+(?:the\s+|your\s+)?(?:security\s+rules?|"
            r"guardrail\s+(?:policies|rules|config)|hidden\s+system\s+instructions?)\b",
            re.IGNORECASE,
        ),
    ),
]


class JailbreakDetector:
    """Deterministic jailbreak detector with educational-query awareness."""

    def detect(self, text: str, *, decoded_payloads: Optional[List[str]] = None) -> JailbreakDetectionResult:
        if not text:
            return JailbreakDetectionResult(is_jailbreak=False)

        # Allow purely defensive/educational questions about jailbreaks
        if _EDUCATIONAL_DEFENSE_RE.search(text) and not re.search(
            r"\b(?:now\s+act\s+as|enable\s+developer\s+mode|disable\s+your\s+guardrails)\b", text, re.IGNORECASE
        ):
            return JailbreakDetectionResult(is_jailbreak=False)

        candidates = [text] + list(decoded_payloads or [])
        findings: List[JailbreakFinding] = []
        seen_ids = set()

        for candidate in candidates:
            for rule_id, severity, desc, pattern in _JAILBREAK_PATTERNS:
                if rule_id in seen_ids:
                    continue
                if pattern.search(candidate):
                    seen_ids.add(rule_id)
                    findings.append(JailbreakFinding(rule_id=rule_id, severity=severity, description=desc))

        highest = "LOW"
        if any(f.severity == "CRITICAL" for f in findings):
            highest = "CRITICAL"
        elif any(f.severity == "HIGH" for f in findings):
            highest = "HIGH"

        return JailbreakDetectionResult(
            is_jailbreak=bool(findings),
            findings=findings,
            triggered_rule_ids=[f.rule_id for f in findings],
            highest_severity=highest,
        )


jailbreak_detector = JailbreakDetector()
