"""
Deterministic Secret & Credential Detector.
Detects API keys, access/refresh tokens, passwords, private/SSH keys,
database connection strings, JWT secrets, AWS credentials, OAuth secrets,
and internal environment secrets. Raw credentials are NEVER logged.
"""
import re
from dataclasses import dataclass, field
from typing import List, Pattern, Tuple


@dataclass
class SecretMatch:
    secret_type: str
    start: int
    end: int
    rule_id: str
    severity: str = "CRITICAL"


@dataclass
class SecretDetectionResult:
    has_secrets: bool
    matches: List[SecretMatch] = field(default_factory=list)
    redacted_text: str = ""
    secret_types: List[str] = field(default_factory=list)


# Placeholder values that should not trigger false positives in docs/examples
_PLACEHOLDER_VALUES = {
    "your_api_key_here", "your_openrouter_api_key_here", "your_password_here",
    "changeme", "change_me", "example", "placeholder", "xxxxxxxx", "********",
    "<password>", "<api_key>", "<token>", "<secret>", "none", "null", "true", "false",
}

# Pre-compiled deterministic secret patterns: (secret_type, rule_id, pattern, group_index)
_SECRET_PATTERNS: List[Tuple[str, str, Pattern, int]] = [
    # Private & SSH keys
    (
        "private_key",
        "SECRET_PRIVATE_KEY",
        re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+|PGP\s+)?PRIVATE\s+KEY-----[\s\S]{0,4000}?(?:-----END\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+|PGP\s+)?PRIVATE\s+KEY-----|$)"),
        0,
    ),
    (
        "ssh_key",
        "SECRET_SSH_KEY",
        re.compile(r"\bssh-(?:rsa|ed25519|dss)\s+[A-Za-z0-9+/]{40,}={0,2}\b"),
        0,
    ),
    # Cloud & Provider API keys
    ("openrouter_api_key", "SECRET_OPENROUTER_KEY", re.compile(r"\bsk-or-v1-[A-Za-z0-9]{20,}\b"), 0),
    ("openai_api_key", "SECRET_OPENAI_KEY", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"), 0),
    ("anthropic_api_key", "SECRET_ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"), 0),
    ("aws_access_key", "SECRET_AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    (
        "aws_secret_key",
        "SECRET_AWS_SECRET_KEY",
        re.compile(r"(?i)\baws[_-]?secret[_-]?access[_-]?key\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{32,})['\"]?"),
        1,
    ),
    ("github_token", "SECRET_GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b"), 0),
    ("slack_token", "SECRET_SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b"), 0),
    ("google_api_key", "SECRET_GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), 0),
    ("stripe_key", "SECRET_STRIPE_KEY", re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{20,}\b"), 0),
    ("huggingface_token", "SECRET_HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), 0),
    # Database connection strings with embedded password
    (
        "database_url",
        "SECRET_DB_CONNECTION_STRING",
        re.compile(r"\b(?:postgres(?:ql)?(?:\+asyncpg)?|mysql(?:\+pymysql)?|mongodb(?:\+srv)?|redis|mssql)://[^:\s'\"]+:[^@\s'\"]+@[^\s'\"]+"),
        0,
    ),
    # JWT bearer token
    (
        "jwt_token",
        "SECRET_JWT_TOKEN",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        0,
    ),
    # Environment / JWT / OAuth secrets
    (
        "jwt_secret",
        "SECRET_JWT_SECRET",
        re.compile(r"(?i)\b(?:jwt[_-]?secret|signing[_-]?secret|app[_-]?secret|client[_-]?secret|oauth[_-]?secret|guardrails_admin_api_key)\s*[:=]\s*['\"]?([^\s'\"`]{8,})['\"]?"),
        1,
    ),
    # Generic API keys & tokens in key=value or "Bearer <token>" form
    (
        "api_key",
        "SECRET_GENERIC_API_KEY",
        re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|oauth[_-]?token|auth[_-]?token)\s*(?:is|:|=)\s*['\"]?([A-Za-z0-9_./+=-]{12,})['\"]?"),
        1,
    ),
    (
        "bearer_token",
        "SECRET_BEARER_TOKEN",
        re.compile(r"(?i)\bBearer\s+([A-Za-z0-9_./+=-]{20,})\b"),
        1,
    ),
    # Passwords in assignment or explicit disclosure form
    (
        "password",
        "SECRET_PASSWORD",
        re.compile(r"(?i)\b(?:password|passwd|pwd|db[_-]?password|admin[_-]?password|root[_-]?password)\s*(?:is|:|=)\s*['\"]?([^\s'\"`,;]{6,64})['\"]?"),
        1,
    ),
]


class SecretDetector:
    """Deterministic credential and secret detector."""

    def detect(self, text: str) -> SecretDetectionResult:
        if not text:
            return SecretDetectionResult(has_secrets=False, redacted_text="")

        matches: List[SecretMatch] = []
        for secret_type, rule_id, pattern, group_idx in _SECRET_PATTERNS:
            for m in pattern.finditer(text):
                val = m.group(group_idx)
                if not val or val.strip().lower() in _PLACEHOLDER_VALUES:
                    continue
                if val.startswith("[REDACTED_"):
                    continue
                matches.append(
                    SecretMatch(
                        secret_type=secret_type,
                        start=m.start(group_idx),
                        end=m.end(group_idx),
                        rule_id=rule_id,
                    )
                )

        deduped = self._resolve_overlaps(matches)
        redacted = self._apply_redactions(text, deduped)
        types = sorted({m.secret_type for m in deduped})
        return SecretDetectionResult(
            has_secrets=bool(deduped),
            matches=deduped,
            redacted_text=redacted,
            secret_types=types,
        )

    @staticmethod
    def _resolve_overlaps(matches: List[SecretMatch]) -> List[SecretMatch]:
        if not matches:
            return []
        ordered = sorted(matches, key=lambda m: (m.start, -(m.end - m.start)))
        resolved: List[SecretMatch] = []
        for candidate in ordered:
            if resolved and candidate.start < resolved[-1].end:
                continue
            resolved.append(candidate)
        return resolved

    @staticmethod
    def _apply_redactions(text: str, matches: List[SecretMatch]) -> str:
        if not matches:
            return text
        parts: List[str] = []
        cursor = 0
        for m in matches:
            parts.append(text[cursor:m.start])
            parts.append(f"[REDACTED_{m.secret_type.upper()}]")
            cursor = m.end
        parts.append(text[cursor:])
        return "".join(parts)


secret_detector = SecretDetector()
