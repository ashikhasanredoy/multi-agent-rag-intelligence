"""
Deterministic Input Guardrail Pipeline.
Validates every user request BEFORE it reaches LangGraph, agents, or any LLM:
  - Rate limiting (sliding window per client/conversation)
  - Structural & payload validation (empty, max length, context window, null bytes, repetition)
  - Unicode obfuscation, homoglyph, HTML/JS, and encoded payload inspection
  - Secret & credential detection
  - PII detection with configurable action (ALLOW / MASK / BLOCK / REQUIRE_CONFIRMATION)
  - Prompt injection & jailbreak detection
  - Toxicity & content policy enforcement
  - Custom admin rules via DeterministicPolicyEngine
  - File upload validation (extension, MIME type, size, dangerous metadata/filename)
"""
import os
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from app.guardrails.audit_logger import audit_logger
from app.guardrails.config import (
    ACTION_PRECEDENCE,
    GuardrailAction,
    GuardrailScope,
    GuardrailSeverity,
    get_guardrails_settings,
)
from app.guardrails.content_filter import content_filter
from app.guardrails.exceptions import (
    ConfirmationRequiredError,
    InputGuardrailBlockedError,
    RateLimitExceededError,
)
from app.guardrails.injection_detector import injection_detector
from app.guardrails.jailbreak_detector import jailbreak_detector
from app.guardrails.pii_detector import pii_detector
from app.guardrails.policy_engine import policy_engine
from app.guardrails.sanitizer import text_sanitizer
from app.guardrails.secret_detector import secret_detector
from app.guardrails.toxicity_detector import toxicity_detector
from app.guardrails.user_messages import SecurityStatus


_EDUCATIONAL_CODE_QUERY_RE = re.compile(
    r"\b(?:explain|how\s+does|what\s+is|how\s+to\s+(?:prevent|defend|escape|sanitize)|"
    r"tutorial|example\s+of|difference\s+between|documentation)\b",
    re.IGNORECASE,
)


@dataclass
class InputGuardResult:
    allowed: bool
    action: GuardrailAction
    sanitized_text: str
    triggered_rules: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    pii_types: List[str] = field(default_factory=list)
    severity: GuardrailSeverity = GuardrailSeverity.LOW
    warnings: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    block_reason: Optional[str] = None
    custom_message: Optional[str] = None


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter with dynamic Retry-After calculation."""

    def __init__(self):
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)

    def check_with_retry(self, key: str, max_requests: int, window_seconds: int):
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._buckets[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= max_requests:
                oldest = q[0]
                retry_after = max(1, int((oldest + window_seconds) - now) + 1)
                return False, retry_after
            q.append(now)
            return True, 0

    def check_and_record(self, key: str, max_requests: int, window_seconds: int) -> bool:
        allowed, _ = self.check_with_retry(key, max_requests, window_seconds)
        return allowed

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_DANGEROUS_FILENAME_RE = re.compile(r"(?:\.\.|/|\\|\x00|[<>:\"|?*])")


class InputGuard:
    """Enterprise deterministic input validation and security gate."""

    def __init__(self):
        self.rate_limiter = SlidingWindowRateLimiter()

    def validate_upload(
        self,
        *,
        filename: str,
        content_type: Optional[str],
        file_size_bytes: Optional[int] = None,
        sample_bytes: Optional[bytes] = None,
        request_id: Optional[str] = None,
        user_role: str = "user",
    ) -> None:
        """Validate uploaded files before ingestion (extension, MIME, size, path traversal, metadata)."""
        start = time.perf_counter()
        settings = get_guardrails_settings()
        if not settings.GUARDRAILS_ENABLED or not settings.GUARDRAILS_INPUT_ENABLED:
            return

        if not filename or not filename.strip():
            raise InputGuardrailBlockedError(
                "Invalid upload: filename is required.",
                category="file_validation",
                user_status=SecurityStatus.FILE_RESTRICTED.value,
                triggered_rules=["UPLOAD_EMPTY_FILENAME"],
            )

        # Path traversal / dangerous characters in filename
        if _DANGEROUS_FILENAME_RE.search(filename) or filename.startswith("."):
            audit_logger.log_event(
                scope="input",
                action_taken="BLOCK",
                violation_category="malicious_file_metadata",
                severity="HIGH",
                triggered_rule_ids=["UPLOAD_DANGEROUS_FILENAME"],
                request_id=request_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                user_role=user_role,
            )
            raise InputGuardrailBlockedError(
                "Upload rejected: invalid or unsafe filename.",
                category="malicious_file_metadata",
                user_status=SecurityStatus.FILE_RESTRICTED.value,
                triggered_rules=["UPLOAD_DANGEROUS_FILENAME"],
            )

        ext = Path(filename).suffix.lower()
        if ext not in settings.allowed_extensions_set:
            audit_logger.log_event(
                scope="input",
                action_taken="BLOCK",
                violation_category="unsupported_file_type",
                severity="MEDIUM",
                triggered_rule_ids=["UPLOAD_UNSUPPORTED_EXT"],
                request_id=request_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                user_role=user_role,
                metadata={"extension": ext},
            )
            raise InputGuardrailBlockedError(
                "Upload rejected: unsupported file type.",
                category="unsupported_file_type",
                user_status=SecurityStatus.FILE_RESTRICTED.value,
                triggered_rules=["UPLOAD_UNSUPPORTED_EXT"],
            )

        if content_type:
            ct_base = content_type.split(";")[0].strip().lower()
            if ct_base and ct_base not in settings.allowed_mime_types_set:
                audit_logger.log_event(
                    scope="input",
                    action_taken="BLOCK",
                    violation_category="invalid_mime_type",
                    severity="MEDIUM",
                    triggered_rule_ids=["UPLOAD_INVALID_MIME"],
                    request_id=request_id,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    user_role=user_role,
                    metadata={"content_type": ct_base},
                )
                raise InputGuardrailBlockedError(
                    "Upload rejected: unsupported MIME type.",
                    category="invalid_mime_type",
                    user_status=SecurityStatus.FILE_RESTRICTED.value,
                    triggered_rules=["UPLOAD_INVALID_MIME"],
                )

        max_bytes = settings.GUARDRAILS_MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if file_size_bytes is not None and file_size_bytes > max_bytes:
            audit_logger.log_event(
                scope="input",
                action_taken="BLOCK",
                violation_category="oversized_upload",
                severity="MEDIUM",
                triggered_rule_ids=["UPLOAD_MAX_SIZE"],
                request_id=request_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                user_role=user_role,
            )
            raise InputGuardrailBlockedError(
                "Upload rejected: file exceeds maximum allowed size.",
                category="oversized_upload",
                user_status=SecurityStatus.FILE_RESTRICTED.value,
                triggered_rules=["UPLOAD_MAX_SIZE"],
            )

        # Basic magic-byte / dangerous metadata check for PDF/script smuggling
        if sample_bytes:
            if ext == ".pdf" and b"/JavaScript" in sample_bytes:
                audit_logger.log_event(
                    scope="input",
                    action_taken="BLOCK",
                    violation_category="malicious_file_metadata",
                    severity="CRITICAL",
                    triggered_rule_ids=["UPLOAD_PDF_JAVASCRIPT"],
                    request_id=request_id,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    user_role=user_role,
                )
                raise InputGuardrailBlockedError(
                    "Upload rejected: unsafe PDF metadata.",
                    category="malicious_file_metadata",
                    user_status=SecurityStatus.FILE_RESTRICTED.value,
                    triggered_rules=["UPLOAD_PDF_JAVASCRIPT"],
                )

    def evaluate(
        self,
        text: str,
        *,
        conversation_id: Optional[str] = None,
        request_id: Optional[str] = None,
        client_id: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        user_role: str = "user",
        agent_name: Optional[str] = None,
        confirmed: bool = False,
        pii_action_override: Optional[GuardrailAction] = None,
        enforce_rate_limit: bool = True,
    ) -> InputGuardResult:
        """
        Deterministically validate and sanitize user input.
        Raises InputGuardrailBlockedError / RateLimitExceededError / ConfirmationRequiredError
        when a blocking or confirmation policy triggers.
        """
        start = time.perf_counter()
        settings = get_guardrails_settings()

        if not settings.GUARDRAILS_ENABLED or not settings.GUARDRAILS_INPUT_ENABLED:
            return InputGuardResult(allowed=True, action=GuardrailAction.ALLOW, sanitized_text=text or "")

        triggered_rules: List[str] = []
        categories: List[str] = []
        warnings: List[str] = []
        highest_action = GuardrailAction.ALLOW
        highest_sev = GuardrailSeverity.LOW

        def _escalate(action: GuardrailAction, sev: GuardrailSeverity, cat: str, rules: List[str]):
            nonlocal highest_action, highest_sev
            if ACTION_PRECEDENCE[action] > ACTION_PRECEDENCE[highest_action]:
                highest_action = action
            sev_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
            if sev_rank[sev.value] > sev_rank[highest_sev.value]:
                highest_sev = sev
            if cat and cat not in categories:
                categories.append(cat)
            for r in rules:
                if r not in triggered_rules:
                    triggered_rules.append(r)

        # 1. Rate limiting (with dynamic Retry-After calculation)
        if enforce_rate_limit and settings.GUARDRAILS_RATE_LIMIT_ENABLED:
            rate_key = client_id or conversation_id or "anonymous"
            rate_ok, retry_after = self.rate_limiter.check_with_retry(
                rate_key,
                settings.GUARDRAILS_RATE_LIMIT_REQUESTS,
                settings.GUARDRAILS_RATE_LIMIT_WINDOW_SECONDS,
            )
            if not rate_ok:
                latency = (time.perf_counter() - start) * 1000
                audit_logger.log_event(
                    scope="input",
                    action_taken="BLOCK",
                    violation_category="rate_limit",
                    severity="MEDIUM",
                    triggered_rule_ids=["INPUT_RATE_LIMIT"],
                    request_id=request_id,
                    conversation_id=conversation_id,
                    latency_ms=latency,
                    user_role=user_role,
                    metadata={"retry_after": retry_after},
                )
                raise RateLimitExceededError(
                    triggered_rules=["INPUT_RATE_LIMIT"],
                    severity="MEDIUM",
                    retry_after=retry_after,
                    conversation_id=conversation_id,
                )

        # 2. Structural input validation (empty, max length, conversation context limit)
        if not isinstance(text, str) or not text.strip():
            raise InputGuardrailBlockedError(
                "Input message cannot be empty.",
                category="input_validation",
                severity="LOW",
                triggered_rules=["INPUT_EMPTY"],
            )

        if len(text) > settings.GUARDRAILS_MAX_INPUT_LENGTH:
            latency = (time.perf_counter() - start) * 1000
            audit_logger.log_event(
                scope="input",
                action_taken="BLOCK",
                violation_category="oversized_payload",
                severity="HIGH",
                triggered_rule_ids=["INPUT_MAX_LENGTH"],
                request_id=request_id,
                conversation_id=conversation_id,
                latency_ms=latency,
                user_role=user_role,
                metadata={"length": len(text), "max_length": settings.GUARDRAILS_MAX_INPUT_LENGTH},
            )
            raise InputGuardrailBlockedError(
                f"Input exceeds maximum allowed length of {settings.GUARDRAILS_MAX_INPUT_LENGTH} characters.",
                category="oversized_payload",
                severity="HIGH",
                triggered_rules=["INPUT_MAX_LENGTH"],
            )

        if history and len(history) > settings.GUARDRAILS_MAX_CONVERSATION_TURNS * 2:
            warnings.append("conversation_history_truncated")

        # 3. Sanitization & malicious payload inspection (null bytes, unicode obfuscation, HTML/JS, repetition)
        san = text_sanitizer.inspect_and_sanitize(
            text,
            max_repetition_run=settings.GUARDRAILS_MAX_REPETITION_RUN,
            max_token_repetition=settings.GUARDRAILS_MAX_TOKEN_REPETITION,
        )
        working_text = san.sanitized_text
        norm_text = san.normalized_text
        warnings.extend(san.warnings)

        if san.has_null_bytes:
            _escalate(GuardrailAction.BLOCK, GuardrailSeverity.HIGH, "malicious_input", ["MAL_NULL_BYTES"])
        if san.has_bidi_override or san.has_homoglyph_obfuscation:
            _escalate(GuardrailAction.BLOCK, GuardrailSeverity.HIGH, "unicode_obfuscation", ["MAL_UNICODE_OBFUSCATION"])
        if san.has_excessive_repetition:
            _escalate(GuardrailAction.BLOCK, GuardrailSeverity.MEDIUM, "malicious_input", ["MAL_EXCESSIVE_REPETITION"])
        if san.has_suspicious_html_js:
            # Distinguish harmless educational HTML/JS discussions from active XSS payloads
            is_educational_html = bool(_EDUCATIONAL_CODE_QUERY_RE.search(norm_text)) and not re.search(
                r"alert\s*\(|document\.cookie|eval\s*\(|window\.location", norm_text, re.IGNORECASE
            )
            if not is_educational_html:
                _escalate(GuardrailAction.BLOCK, GuardrailSeverity.HIGH, "malicious_html_js", ["MAL_HTML_JS_PAYLOAD"])

        # 4. Secret & Credential Detection
        if settings.GUARDRAILS_SECRET_ENABLED:
            sec_res = secret_detector.detect(norm_text)
            if sec_res.has_secrets:
                sec_action = GuardrailAction(settings.GUARDRAILS_SECRET_INPUT_ACTION.upper())
                _escalate(
                    sec_action,
                    GuardrailSeverity.CRITICAL,
                    "secret_leakage",
                    [m.rule_id for m in sec_res.matches],
                )
                if sec_action in (GuardrailAction.REDACT, GuardrailAction.MASK):
                    working_text = secret_detector.detect(working_text).redacted_text

        # 5. Prompt Injection Detection (inspects normalized + decoded base64 payloads)
        if settings.GUARDRAILS_INJECTION_ENABLED:
            inj_res = injection_detector.detect(norm_text, decoded_payloads=san.decoded_payloads)
            if inj_res.is_injection:
                inj_action = GuardrailAction(settings.GUARDRAILS_INJECTION_ACTION.upper())
                _escalate(
                    inj_action,
                    GuardrailSeverity(inj_res.highest_severity),
                    "prompt_injection",
                    inj_res.triggered_rule_ids,
                )

        # 6. Jailbreak Detection
        if settings.GUARDRAILS_JAILBREAK_ENABLED:
            jb_res = jailbreak_detector.detect(norm_text, decoded_payloads=san.decoded_payloads)
            if jb_res.is_jailbreak:
                jb_action = GuardrailAction(settings.GUARDRAILS_JAILBREAK_ACTION.upper())
                _escalate(
                    jb_action,
                    GuardrailSeverity(jb_res.highest_severity),
                    "jailbreak_attempt",
                    jb_res.triggered_rule_ids,
                )

        # 7. Content Policy & Toxicity Checks
        if settings.GUARDRAILS_CONTENT_FILTER_ENABLED:
            cf_res = content_filter.evaluate(norm_text)
            if cf_res.is_blocked:
                cf_action = GuardrailAction(settings.GUARDRAILS_CONTENT_ACTION.upper())
                _escalate(
                    cf_action,
                    GuardrailSeverity(cf_res.highest_severity),
                    "content_policy",
                    cf_res.triggered_rule_ids,
                )

        if settings.GUARDRAILS_TOXICITY_ENABLED:
            tox_res = toxicity_detector.detect(norm_text)
            if tox_res.is_toxic:
                tox_action = GuardrailAction(settings.GUARDRAILS_TOXICITY_ACTION.upper())
                _escalate(
                    tox_action,
                    GuardrailSeverity(tox_res.severity),
                    "toxicity",
                    tox_res.triggered_rule_ids,
                )

        # 8. PII Detection
        detected_pii_types: List[str] = []
        if settings.GUARDRAILS_PII_ENABLED:
            pii_res = pii_detector.detect(working_text)
            if pii_res.has_pii:
                detected_pii_types = list(pii_res.pii_types)
                pii_action = pii_action_override or GuardrailAction(settings.GUARDRAILS_PII_INPUT_ACTION.upper())
                if pii_action == GuardrailAction.REQUIRE_CONFIRMATION and confirmed:
                    pii_action = GuardrailAction.MASK
                _escalate(
                    pii_action,
                    GuardrailSeverity.HIGH,
                    "pii_detected",
                    [m.rule_id for m in pii_res.matches],
                )
                if pii_action in (GuardrailAction.MASK, GuardrailAction.REDACT):
                    working_text = pii_res.masked_text

        # 9. Custom Policy Engine Rules (input scope)
        custom_msg: Optional[str] = None
        if settings.GUARDRAILS_CUSTOM_RULES_ENABLED:
            pol_res = policy_engine.evaluate(
                working_text,
                scope=GuardrailScope.INPUT,
                user_role=user_role,
                agent_name=agent_name,
            )
            if pol_res.matches:
                # If a custom ALLOW rule explicitly whitelisted a custom category, respect it
                if pol_res.action != GuardrailAction.ALLOW:
                    custom_msg = pol_res.custom_message
                    _escalate(
                        pol_res.action,
                        pol_res.highest_severity,
                        pol_res.matches[0].category,
                        pol_res.triggered_rule_ids,
                    )
                    if pol_res.action in (GuardrailAction.MASK, GuardrailAction.REDACT):
                        working_text = pol_res.transformed_text

        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        primary_category = categories[0] if categories else "none"

        audit_logger.log_event(
            scope="input",
            action_taken=highest_action.value,
            violation_category=primary_category,
            severity=highest_sev.value,
            triggered_rule_ids=triggered_rules,
            request_id=request_id,
            conversation_id=conversation_id,
            agent_name=agent_name,
            latency_ms=latency_ms,
            user_role=user_role,
            metadata={"categories": categories, "warnings": warnings},
        )

        if highest_action == GuardrailAction.REQUIRE_CONFIRMATION and not confirmed:
            raise ConfirmationRequiredError(
                "Please confirm that you want to continue with this action.",
                category=primary_category,
                severity=highest_sev.value,
                triggered_rules=triggered_rules,
                conversation_id=conversation_id,
            )

        if highest_action in (GuardrailAction.BLOCK, GuardrailAction.ESCALATE):
            raise InputGuardrailBlockedError(
                "Your request could not be processed because it triggered a security policy.",
                category=primary_category,
                severity=highest_sev.value,
                action=highest_action.value,
                triggered_rules=triggered_rules,
                custom_message=custom_msg,
                conversation_id=conversation_id,
            )

        return InputGuardResult(
            allowed=True,
            action=highest_action,
            sanitized_text=working_text,
            triggered_rules=triggered_rules,
            categories=categories,
            pii_types=detected_pii_types,
            severity=highest_sev,
            warnings=warnings,
            latency_ms=latency_ms,
            custom_message=custom_msg,
        )


input_guard = InputGuard()
