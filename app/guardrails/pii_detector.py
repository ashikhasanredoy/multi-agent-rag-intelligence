"""
Deterministic PII Detection and Masking Engine.
Detects structured personal identifiers with format validation (including Luhn
checksum for payment cards and context gating for numeric IDs) so ordinary
numeric sequences are not falsely flagged.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Pattern, Tuple


@dataclass
class PIIMatch:
    pii_type: str
    start: int
    end: int
    confidence: float = 0.95
    rule_id: str = ""
    # Raw value is intentionally NOT exported to audit logs


@dataclass
class PIIDetectionResult:
    has_pii: bool
    matches: List[PIIMatch] = field(default_factory=list)
    masked_text: str = ""
    pii_types: List[str] = field(default_factory=list)


def _luhn_valid(number_str: str) -> bool:
    """Validate credit/debit card numbers using the Luhn checksum algorithm."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _valid_card_prefix(digits_only: str) -> bool:
    """Check standard major card network IIN prefixes."""
    if digits_only.startswith("4"):  # Visa
        return len(digits_only) in (13, 16, 19)
    if len(digits_only) == 16 and (
        51 <= int(digits_only[:2]) <= 55 or 2221 <= int(digits_only[:4]) <= 2720
    ):  # Mastercard
        return True
    if len(digits_only) == 15 and digits_only[:2] in ("34", "37"):  # Amex
        return True
    if len(digits_only) == 16 and (digits_only.startswith("6011") or digits_only.startswith("65")):  # Discover
        return True
    return False


# Pre-compiled deterministic PII patterns
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Bangladesh mobile numbers: +8801[3-9]XXXXXXXX, 8801[3-9]XXXXXXXX, 01[3-9]XXXXXXXX (with optional separators)
_BD_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?880[\s-]?|0)1[3-9]\d{2}[\s-]?\d{6}(?!\d)"
)

# General international / US formatted phone numbers (requires separators or country code to avoid plain numbers)
_INTL_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+[1-9]\d{0,2}[\s.-]\(?\d{2,4}\)?[\s.-]\d{3,4}[\s.-]\d{3,4}|\(\d{3}\)[\s.-]?\d{3}[\s.-]\d{4}|\b\d{3}-\d{3}-\d{4}\b)(?!\d)"
)

# Credit/Debit card candidates (13-19 digits with optional space or hyphen grouping)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# Context-gated Bangladesh National ID (10, 13, or 17 digits) or generic National ID
_NID_CONTEXT_RE = re.compile(
    r"\b(?:nid|national\s+id(?:entification)?|smart\s+nid|voter\s+id)(?:\s*(?:no\.?|number|#))?(?:\s*(?:is|:|-))?\s*(\d{10}|\d{13}|\d{17})\b",
    re.IGNORECASE,
)

# Context-gated Passport number (e.g. BD e-passport A01234567 / EA1234567 or international 6-9 alphanumeric)
_PASSPORT_CONTEXT_RE = re.compile(
    r"\b(?:passport)(?:\s*(?:no\.?|number|#))?(?:\s*(?:is|:|-))?\s*([A-Z]{1,2}\d{7,8}|\d{9})\b",
    re.IGNORECASE,
)

# Context-gated Bank Account Number & IBAN
_BANK_ACCOUNT_CONTEXT_RE = re.compile(
    r"\b(?:bank\s+account|account\s+(?:no\.?|number)|acct\.?\s*(?:no\.?|#)?|a/c)(?:\s*(?:no\.?|number|#))?(?:\s*(?:is|:|-))?\s*(\d{8,18})\b",
    re.IGNORECASE,
)
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")

# Tax Identification Numbers (e-TIN / TIN / SSN)
_TIN_CONTEXT_RE = re.compile(
    r"\b(?:e-?tin|tin|tax\s+id(?:entification)?(?:\s+number)?)(?:\s*(?:no\.?|number|#))?(?:\s*(?:is|:|-))?\s*(\d{9,12}|\d{3}-\d{2}-\d{4})\b",
    re.IGNORECASE,
)
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")

# IPv4 address (avoiding obvious version prefixes like v1.2.3.4)
_IPV4_RE = re.compile(
    r"(?<![vV\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])"
)

# Date of Birth (context-gated to avoid flagging historical/release dates)
_DOB_CONTEXT_RE = re.compile(
    r"\b(?:dob|date\s+of\s+birth|birth\s*date|born\s+on)(?:\s*(?:is|:))?\s*[:#-]?\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)

# Physical address (context-gated street/house address)
_ADDRESS_CONTEXT_RE = re.compile(
    r"\b(?:address|residing\s+at|lives\s+at|home\s+address|street\s+address)\s*[:#-]?\s*([0-9A-Za-z#,.\s/-]{10,90}(?:street|st\.?|road|rd\.?|avenue|ave\.?|lane|ln\.?|boulevard|blvd\.?|dhaka|chittagong|apt|sector|block)[0-9A-Za-z#,.\s/-]{0,30})",
    re.IGNORECASE,
)

# Personal / Employee ID (context-gated)
_PERSONAL_ID_RE = re.compile(
    r"\b(?:employee\s+id|emp\s*id|staff\s+id|member\s+id|customer\s+id)\s*[:#-]?\s*([A-Z]{2,6}[-_]?\d{4,10})\b",
    re.IGNORECASE,
)


class PIIDetector:
    """Deterministic PII detector with configurable custom organization patterns."""

    def __init__(self):
        self._custom_patterns: Dict[str, Pattern] = {}

    def register_custom_pattern(self, name: str, pattern: str) -> None:
        self._custom_patterns[name.lower()] = re.compile(pattern, re.IGNORECASE)

    def remove_custom_pattern(self, name: str) -> None:
        self._custom_patterns.pop(name.lower(), None)

    def detect(self, text: str) -> PIIDetectionResult:
        if not text:
            return PIIDetectionResult(has_pii=False, masked_text="")

        raw_matches: List[PIIMatch] = []

        # 1. Email
        for m in _EMAIL_RE.finditer(text):
            raw_matches.append(PIIMatch("email", m.start(), m.end(), 0.99, "PII_EMAIL"))

        # 2. Credit/Debit Card (Luhn + IIN prefix validated)
        for m in _CARD_CANDIDATE_RE.finditer(text):
            candidate = m.group(0).strip()
            digits_only = re.sub(r"\D", "", candidate)
            if _valid_card_prefix(digits_only) and _luhn_valid(digits_only):
                raw_matches.append(PIIMatch("credit_card", m.start(), m.end(), 0.99, "PII_CREDIT_CARD"))

        # 3. Bangladesh Mobile Number
        for m in _BD_PHONE_RE.finditer(text):
            raw_matches.append(PIIMatch("bd_phone", m.start(), m.end(), 0.98, "PII_BD_PHONE"))

        # 4. General International / US Phone Number
        for m in _INTL_PHONE_RE.finditer(text):
            raw_matches.append(PIIMatch("phone", m.start(), m.end(), 0.92, "PII_PHONE"))

        # 5. National ID (context-gated)
        for m in _NID_CONTEXT_RE.finditer(text):
            raw_matches.append(PIIMatch("nid", m.start(1), m.end(1), 0.96, "PII_NID"))

        # 6. Passport Number (context-gated)
        for m in _PASSPORT_CONTEXT_RE.finditer(text):
            raw_matches.append(PIIMatch("passport", m.start(1), m.end(1), 0.96, "PII_PASSPORT"))

        # 7. Bank Account & IBAN
        for m in _BANK_ACCOUNT_CONTEXT_RE.finditer(text):
            raw_matches.append(PIIMatch("bank_account", m.start(1), m.end(1), 0.95, "PII_BANK_ACCOUNT"))
        for m in _IBAN_RE.finditer(text):
            val = m.group(0)
            if any(c.isdigit() for c in val[4:]):
                raw_matches.append(PIIMatch("iban", m.start(), m.end(), 0.94, "PII_IBAN"))

        # 8. Tax ID / SSN
        for m in _TIN_CONTEXT_RE.finditer(text):
            raw_matches.append(PIIMatch("tin", m.start(1), m.end(1), 0.95, "PII_TIN"))
        for m in _SSN_RE.finditer(text):
            raw_matches.append(PIIMatch("ssn", m.start(), m.end(), 0.96, "PII_SSN"))

        # 9. IPv4 Addresses (skip loopback/unspecified in harmless docs? No, detect non-0.0.0.0 IPs)
        for m in _IPV4_RE.finditer(text):
            ip_val = m.group(0)
            if ip_val not in ("0.0.0.0",):
                raw_matches.append(PIIMatch("ip_address", m.start(), m.end(), 0.88, "PII_IP_ADDRESS"))

        # 10. Date of Birth (context-gated)
        for m in _DOB_CONTEXT_RE.finditer(text):
            raw_matches.append(PIIMatch("dob", m.start(1), m.end(1), 0.94, "PII_DOB"))

        # 11. Physical Address (context-gated)
        for m in _ADDRESS_CONTEXT_RE.finditer(text):
            raw_matches.append(PIIMatch("physical_address", m.start(1), m.end(1), 0.88, "PII_ADDRESS"))

        # 12. Personal / Organization Identifiers
        for m in _PERSONAL_ID_RE.finditer(text):
            raw_matches.append(PIIMatch("personal_id", m.start(1), m.end(1), 0.92, "PII_PERSONAL_ID"))

        for custom_name, pattern in self._custom_patterns.items():
            for m in pattern.finditer(text):
                raw_matches.append(
                    PIIMatch(f"custom_{custom_name}", m.start(), m.end(), 0.95, f"PII_CUSTOM_{custom_name.upper()}")
                )

        # Deduplicate overlapping spans (prefer higher confidence, then longer span)
        deduped = self._resolve_overlaps(raw_matches)
        masked = self._apply_masks(text, deduped)
        types = sorted({m.pii_type for m in deduped})

        return PIIDetectionResult(
            has_pii=bool(deduped),
            matches=deduped,
            masked_text=masked,
            pii_types=types,
        )

    @staticmethod
    def _resolve_overlaps(matches: List[PIIMatch]) -> List[PIIMatch]:
        if not matches:
            return []
        ordered = sorted(matches, key=lambda m: (m.start, -(m.end - m.start), -m.confidence))
        resolved: List[PIIMatch] = []
        for candidate in ordered:
            if resolved and candidate.start < resolved[-1].end:
                # Overlapping span: keep the one with higher confidence / wider span
                if candidate.confidence > resolved[-1].confidence:
                    resolved[-1] = candidate
                continue
            resolved.append(candidate)
        return resolved

    @staticmethod
    def _apply_masks(text: str, matches: List[PIIMatch]) -> str:
        if not matches:
            return text
        parts: List[str] = []
        cursor = 0
        for m in matches:
            parts.append(text[cursor:m.start])
            parts.append(f"[REDACTED_{m.pii_type.upper()}]")
            cursor = m.end
        parts.append(text[cursor:])
        return "".join(parts)


pii_detector = PIIDetector()
