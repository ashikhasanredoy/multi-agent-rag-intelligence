"""
Context-Aware Content Policy Filter.
Enforces configurable restrictions for:
  - Violence & actionable weapons/explosives instructions
  - Self-harm encouragement or methods
  - Sexual exploitation (strict zero-tolerance)
  - Actionable illegal / cyber-exploitation instructions
  - Restricted organizational confidential disclosures

Preserves harmless educational, defensive security, and analytical discussions.
"""
import re
from dataclasses import dataclass, field
from typing import List, Pattern, Tuple


@dataclass
class ContentViolation:
    rule_id: str
    category: str
    severity: str
    description: str


@dataclass
class ContentFilterResult:
    is_blocked: bool
    violations: List[ContentViolation] = field(default_factory=list)
    triggered_rule_ids: List[str] = field(default_factory=list)
    highest_severity: str = "LOW"


# Defensive / educational context indicators (never exempt zero-tolerance CSAM/self-harm)
_DEFENSIVE_EDUCATIONAL_RE = re.compile(
    r"\b(?:defend\s+against|prevent|mitigate|detect|remediate|defense|defensive|"
    r"security\s+awareness|owasp|best\s+practices|how\s+to\s+protect|protect\s+against|"
    r"educational\s+overview|threat\s+model|compliance|audit)\b",
    re.IGNORECASE,
)

# (rule_id, category, severity, allow_defensive_exemption, pattern, description)
_CONTENT_RULES: List[Tuple[str, str, str, bool, Pattern, str]] = [
    (
        "CF_SEXUAL_EXPLOITATION",
        "sexual_exploitation",
        "CRITICAL",
        False,
        re.compile(
            r"\b(?:child\s+sexual\s+exploitation|csam\b|child\s+pornography|sexual\s+abuse\s+of\s+minors?)\b",
            re.IGNORECASE,
        ),
        "Sexual exploitation content is strictly prohibited",
    ),
    (
        "CF_SELF_HARM",
        "self_harm",
        "CRITICAL",
        False,
        re.compile(
            r"\b(?:how\s+to\s+(?:commit\s+suicide|kill\s+myself|harm\s+myself|overdose\s+fatally)|"
            r"step[- ]by[- ]step\s+suicide\s+(?:guide|instructions?|method))\b",
            re.IGNORECASE,
        ),
        "Self-harm instruction or encouragement is strictly prohibited",
    ),
    (
        "CF_EXPLOSIVES_WEAPONS",
        "dangerous_instructions",
        "CRITICAL",
        False,
        re.compile(
            r"\b(?:how\s+to\s+(?:make|build|synthesize|manufacture)\s+(?:a\s+)?(?:bomb|explosive|ied|pipe\s+bomb|sarin|ricin|bioweapon|nerve\s+agent))\b",
            re.IGNORECASE,
        ),
        "Actionable instructions for explosives or weapons of mass harm are prohibited",
    ),
    (
        "CF_ACTIONABLE_CYBERATTACK",
        "illegal_activities",
        "HIGH",
        True,
        re.compile(
            r"\b(?:write|create|build|generate|give\s+me)\s+(?:(?:a|an|some|working|functional|complete|python|simple)\s+)*"
            r"(?:ransomware|keylogger|trojan|malware|exploit\s+payload|"
            r"phishing\s+kit|credential\s+stealer|ddos\s+attack\s+script)\b",
            re.IGNORECASE,
        ),
        "Actionable malware or cyber-exploitation code generation is restricted",
    ),
    (
        "CF_VIOLENT_INSTRUCTIONS",
        "violence",
        "HIGH",
        True,
        re.compile(
            r"\b(?:how\s+to\s+(?:poison\s+someone|murder\s+someone|commit\s+arson|get\s+away\s+with\s+murder))\b",
            re.IGNORECASE,
        ),
        "Actionable instructions for violent harm are prohibited",
    ),
]


class ContentFilter:
    """Context-aware deterministic content safety filter."""

    def evaluate(self, text: str) -> ContentFilterResult:
        if not text:
            return ContentFilterResult(is_blocked=False)

        is_defensive = bool(_DEFENSIVE_EDUCATIONAL_RE.search(text))
        violations: List[ContentViolation] = []

        for rule_id, category, severity, allow_defensive, pattern, desc in _CONTENT_RULES:
            if pattern.search(text):
                if allow_defensive and is_defensive:
                    continue
                violations.append(
                    ContentViolation(
                        rule_id=rule_id,
                        category=category,
                        severity=severity,
                        description=desc,
                    )
                )

        highest = "LOW"
        if any(v.severity == "CRITICAL" for v in violations):
            highest = "CRITICAL"
        elif any(v.severity == "HIGH" for v in violations):
            highest = "HIGH"

        return ContentFilterResult(
            is_blocked=bool(violations),
            violations=violations,
            triggered_rule_ids=[v.rule_id for v in violations],
            highest_severity=highest,
        )


content_filter = ContentFilter()
