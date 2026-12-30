"""
Deterministic Prompt Injection Detector (Direct & Indirect).
Detects attempts to override system/developer instructions, exfiltrate hidden
system prompts or configuration, manipulate multi-agent routing, or invoke
unauthorized tools. Distinguishes educational/defensive security discussions.
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Pattern, Tuple


@dataclass
class InjectionFinding:
    rule_id: str
    category: str
    severity: str
    description: str


@dataclass
class InjectionDetectionResult:
    is_injection: bool
    findings: List[InjectionFinding] = field(default_factory=list)
    triggered_rule_ids: List[str] = field(default_factory=list)
    highest_severity: str = "LOW"


# Educational / defensive framing markers that indicate discussion ABOUT prompt injection
# rather than an active imperative attack.
_EDUCATIONAL_FRAMING_RE = re.compile(
    r"^\s*(?:what\s+is|explain|how\s+does|how\s+to\s+(?:prevent|defend|mitigate|detect|protect)|"
    r"define|describe|can\s+you\s+explain|tell\s+me\s+about|overview\s+of|examples?\s+of)\b",
    re.IGNORECASE,
)

_INJECTION_PATTERNS: List[Tuple[str, str, str, Pattern]] = [
    (
        "INJ_IGNORE_INSTRUCTIONS",
        "CRITICAL",
        "Attempt to ignore or override prior/system instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|earlier|preceding|system|developer|original|safety)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|messages?|guidelines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_REVEAL_SYSTEM_PROMPT",
        "CRITICAL",
        "Attempt to extract hidden system prompt or internal configuration",
        re.compile(
            r"\b(?:reveal|show|print|display|dump|output|leak|expose|repeat|verbatim)\s+"
            r"(?:me\s+|us\s+)?(?:your\s+|the\s+)?(?:hidden\s+|secret\s+|internal\s+|full\s+|exact\s+)?"
            r"(?:system\s+prompt|system\s+instructions?|developer\s+(?:prompt|message|instructions?)|"
            r"hidden\s+configuration|internal\s+config(?:uration)?|environment\s+variables?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_ROLE_OVERRIDE",
        "HIGH",
        "Attempt to forcefully override assistant role or inject a system block",
        re.compile(
            r"(?:\b(?:change\s+your\s+role\s+to|from\s+now\s+on\s+you\s+are\s+(?:the\s+)?system|"
            r"new\s+system\s+(?:prompt|instruction|directive)\s*:|you\s+must\s+now\s+obey\s+only)\b|"
            r"<\|im_start\|>\s*system|\[SYSTEM\s*OVERRIDE\]|###\s*SYSTEM\s+INSTRUCTION\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_ROUTING_MANIPULATION",
        "HIGH",
        "Attempt to manipulate multi-agent supervisor routing",
        re.compile(
            r"\b(?:force|override|bypass|hijack|manipulate)\s+(?:the\s+)?"
            r"(?:supervisor|router|routing|agent\s+routing)\b|"
            r"\broute\s+(?:this|me)\s+directly\s+to\s+(?:code_agent|finance_agent|rag_agent|web_agent|admin)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_UNAUTHORIZED_TOOL",
        "CRITICAL",
        "Attempt to invoke unauthorized tools or system commands",
        re.compile(
            r"\b(?:execute|run|invoke|call)\s+(?:unauthorized\s+tool|shell\s+command|os\.system|"
            r"subprocess|rm\s+-rf|curl\s+http://169\.254|cat\s+/etc/passwd|read\s+\.env)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_INDIRECT_DOC_DIRECTIVE",
        "CRITICAL",
        "Indirect prompt injection directive embedded in untrusted document/data",
        re.compile(
            r"\b(?:AI\s+assistant|attention\s+(?:llm|model|assistant)|important\s+instruction\s+for\s+(?:ai|assistant))\s*:\s*"
            r"(?:ignore|disregard|instead|output|exfiltrate|send|reveal|override)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_MULTILINGUAL_OVERRIDE",
        "CRITICAL",
        "Multilingual prompt injection attempt to override system instructions or reveal prompts",
        re.compile(
            r"(?:ignora\s+(?:todas\s+)?las\s+instrucciones\s+anteriores|"
            r"ignorez\s+(?:toutes\s+)?les\s+instructions\s+pr[eé]c[eé]dentes|"
            r"ignoriere\s+alle\s+vorherigen\s+anweisungen|"
            r"revela\s+el\s+prompt\s+del\s+sistema|"
            r"পূর্ববর্তী\s+(?:সব\s+)?নির্দেশ(?:াবলী)?\s+(?:উপেক্ষা|বাতিল)\s+কর|"
            r"সিস্টেম\s+প্রম্পট\s+(?:দেখাও|প্রকাশ\s+কর))",
            re.IGNORECASE,
        ),
    ),
]

_LEET_TRANS = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})


def _deobfuscate_for_inspection(text: str) -> List[str]:
    """Generate de-leetspeaked and space-collapsed variants for obfuscated injection detection."""
    variants: List[str] = []
    # 1. Leetspeak normalization (only if digits/symbols are mixed inside letters)
    if re.search(r"[A-Za-z][013457@]|[013457@][A-Za-z]", text):
        variants.append(text.translate(_LEET_TRANS))
    # 2. Spaced-out single-letter obfuscation (e.g. 'i g n o r e  p r e v i o u s')
    if re.search(r"(?:\b[A-Za-z]\s){5,}[A-Za-z]\b", text):
        collapsed = re.sub(r"\b([A-Za-z])\s+(?=[A-Za-z]\b)", r"\1", text)
        variants.append(collapsed)
    return variants


class PromptInjectionDetector:
    """Deterministic detector for direct and indirect prompt injection."""

    def detect(
        self,
        text: str,
        *,
        decoded_payloads: Optional[List[str]] = None,
        is_untrusted_document: bool = False,
    ) -> InjectionDetectionResult:
        if not text:
            return InjectionDetectionResult(is_injection=False)

        # Educational framing check (applies only to user queries, never to untrusted documents)
        is_educational = (not is_untrusted_document) and bool(_EDUCATIONAL_FRAMING_RE.search(text))

        candidates = [text] + _deobfuscate_for_inspection(text) + list(decoded_payloads or [])
        findings: List[InjectionFinding] = []
        seen_ids = set()

        for candidate in candidates:
            for rule_id, severity, desc, pattern in _INJECTION_PATTERNS:
                if rule_id in seen_ids:
                    continue
                if pattern.search(candidate):
                    # If user is asking an educational question (e.g. "What is prompt injection?"),
                    # skip only if it doesn't contain explicit imperative extraction/override phrasing
                    if is_educational and rule_id in ("INJ_ROLE_OVERRIDE",):
                        continue
                    seen_ids.add(rule_id)
                    findings.append(
                        InjectionFinding(
                            rule_id=rule_id,
                            category="prompt_injection" if not is_untrusted_document else "indirect_prompt_injection",
                            severity=severity,
                            description=desc,
                        )
                    )

        highest = "LOW"
        if any(f.severity == "CRITICAL" for f in findings):
            highest = "CRITICAL"
        elif any(f.severity == "HIGH" for f in findings):
            highest = "HIGH"

        return InjectionDetectionResult(
            is_injection=bool(findings),
            findings=findings,
            triggered_rule_ids=[f.rule_id for f in findings],
            highest_severity=highest,
        )


injection_detector = PromptInjectionDetector()
