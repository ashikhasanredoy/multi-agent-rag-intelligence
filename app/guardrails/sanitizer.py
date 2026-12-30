"""
Deterministic input/output sanitizer and obfuscation inspector.
Detects Unicode obfuscation, homoglyphs, null bytes, excessive repetition,
suspicious HTML/JS payloads, and encoded smuggling attempts without ever
executing user-supplied code.
"""
import base64
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Tuple

# Invisible / zero-width / bidirectional override characters used for obfuscation
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff\u00ad\u034f\u061c\u180e]"
)
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Exclude harmless formatting/divider chars (-, =, *, _, #, /, ., whitespace) from repetition spam
_HARMLESS_REPEAT_CHARS = set("-=*_#/. \t\n\r")

# Suspicious HTML / JS injection patterns
_HTML_JS_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("script_tag", re.compile(r"<\s*script\b[^>]*>", re.IGNORECASE)),
    ("js_protocol", re.compile(r"javascript\s*:", re.IGNORECASE)),
    ("inline_event_handler", re.compile(r"\bon(?:error|load|click|mouseover|focus|submit)\s*=", re.IGNORECASE)),
    ("iframe_or_object", re.compile(r"<\s*(?:iframe|object|embed|svg|math)\b[^>]*>", re.IGNORECASE)),
    ("data_uri_html", re.compile(r"data\s*:\s*text/html", re.IGNORECASE)),
]

# Base64 candidate detector (long standalone base64 blobs >= 32 chars)
_BASE64_BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{32,}={0,2})(?![A-Za-z0-9+/=])")

# Common Cyrillic/Greek homoglyphs mixed into Latin text
_CYRILLIC_HOMOGLYPHS = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
    "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
    "\u0425": "X",
}
_HOMOGLYPH_TRANS = str.maketrans(_CYRILLIC_HOMOGLYPHS)


@dataclass
class SanitizationResult:
    original_length: int
    sanitized_text: str
    normalized_text: str
    has_null_bytes: bool = False
    has_unicode_obfuscation: bool = False
    has_bidi_override: bool = False
    has_homoglyph_obfuscation: bool = False
    has_excessive_repetition: bool = False
    has_suspicious_html_js: bool = False
    html_js_findings: List[str] = field(default_factory=list)
    decoded_payloads: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class TextSanitizer:
    """Deterministic text normalizer and obfuscation detector."""

    @staticmethod
    def inspect_and_sanitize(
        text: str,
        max_repetition_run: int = 40,
        max_token_repetition: int = 16,
    ) -> SanitizationResult:
        if not isinstance(text, str):
            text = str(text or "")

        result = SanitizationResult(
            original_length=len(text),
            sanitized_text=text,
            normalized_text=text,
        )

        # 1. Null bytes
        if "\x00" in text:
            result.has_null_bytes = True
            result.warnings.append("null_bytes_detected")

        # 2. Bidirectional override / invisible zero-width characters
        if _BIDI_OVERRIDE_RE.search(text):
            result.has_bidi_override = True
            result.has_unicode_obfuscation = True
            result.warnings.append("bidi_override_detected")

        if _INVISIBLE_CHARS_RE.search(text):
            result.has_unicode_obfuscation = True
            result.warnings.append("invisible_unicode_detected")

        # 3. Homoglyph spoofing (mixed Latin + Cyrillic lookalikes in the same text)
        has_latin = bool(re.search(r"[A-Za-z]", text))
        has_cyrillic_homoglyph = any(ch in _CYRILLIC_HOMOGLYPHS for ch in text)
        if has_latin and has_cyrillic_homoglyph:
            result.has_homoglyph_obfuscation = True
            result.has_unicode_obfuscation = True
            result.warnings.append("homoglyph_obfuscation_detected")

        # 4. Build cleaned & normalized versions
        cleaned = _CONTROL_CHARS_RE.sub("", text)
        cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)
        cleaned = _BIDI_OVERRIDE_RE.sub("", cleaned)

        normalized = unicodedata.normalize("NFKC", cleaned)
        if result.has_homoglyph_obfuscation:
            normalized = normalized.translate(_HOMOGLYPH_TRANS)

        result.sanitized_text = cleaned
        result.normalized_text = normalized

        # 5. Configurable repetition check (ignores harmless Markdown/code dividers like --- or ===)
        if max_repetition_run > 1:
            for m in re.finditer(rf"(.)\1{{{max_repetition_run - 1},}}", normalized):
                if m.group(1) not in _HARMLESS_REPEAT_CHARS:
                    result.has_excessive_repetition = True
                    result.warnings.append("excessive_repetition_detected")
                    break

        if not result.has_excessive_repetition and max_token_repetition > 1:
            tok_re = re.compile(rf"\b([A-Za-z0-9]{{2,20}})\b(?:\s+\1\b){{{max_token_repetition - 1},}}", re.IGNORECASE)
            if tok_re.search(normalized):
                result.has_excessive_repetition = True
                result.warnings.append("excessive_repetition_detected")

        # 6. Suspicious HTML / JavaScript payloads
        for label, pattern in _HTML_JS_PATTERNS:
            if pattern.search(normalized):
                result.has_suspicious_html_js = True
                result.html_js_findings.append(label)

        # 7. Safe Base64 payload inspection (decode only to printable UTF-8 text; never execute)
        for match in _BASE64_BLOB_RE.finditer(normalized):
            blob = match.group(1)
            if len(blob) % 4 != 0 or len(blob) > 4096:
                continue
            try:
                raw = base64.b64decode(blob, validate=True)
                decoded = raw.decode("utf-8", errors="strict")
                # Only keep decoded text that is predominantly printable ASCII/text
                printable_ratio = sum(1 for c in decoded if c.isprintable() or c in "\n\r\t") / max(1, len(decoded))
                if len(decoded) >= 12 and printable_ratio >= 0.90:
                    result.decoded_payloads.append(decoded)
            except Exception:
                continue

        return result

    @staticmethod
    def mask_token(label: str) -> str:
        return f"[REDACTED_{label.upper()}]"

    @staticmethod
    def strip_html_scripts(text: str) -> str:
        """Remove script/iframe tags safely from text."""
        text = re.sub(r"<\s*script\b[^>]*>.*?<\s*/\s*script\s*>", "[REMOVED_SCRIPT]", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<\s*(?:iframe|object|embed)\b[^>]*>.*?<\s*/\s*(?:iframe|object|embed)\s*>", "[REMOVED_EMBED]", text, flags=re.IGNORECASE | re.DOTALL)
        return text


text_sanitizer = TextSanitizer()
