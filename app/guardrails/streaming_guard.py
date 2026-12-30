"""
Secure Streaming Guardrail.
Protects Server-Sent Events (SSE) token streams:
  - Never releases unvalidated tokens
  - Maintains a rolling lookahead buffer to catch secrets, PII, or policy violations
    split across token boundaries (e.g. 'sk-or-v1-' + 'abc123...')
  - Redacts or cancels the stream immediately on blocking violations
  - Handles incomplete Markdown fences on stream finalization
"""
from dataclasses import dataclass, field
from typing import List, Optional

from app.guardrails.audit_logger import audit_logger
from app.guardrails.config import GuardrailAction, GuardrailScope, get_guardrails_settings
from app.guardrails.content_filter import content_filter
from app.guardrails.pii_detector import pii_detector
from app.guardrails.policy_engine import policy_engine
from app.guardrails.secret_detector import secret_detector


@dataclass
class StreamChunkDecision:
    safe_to_emit: str = ""
    cancelled: bool = False
    cancel_reason: Optional[str] = None
    triggered_rules: List[str] = field(default_factory=list)


class StreamingGuard:
    """
    Rolling-buffer streaming validator.
    Holds a trailing window of `buffer_chars` characters so multi-token secrets/PII
    are detected before any partial fragment is flushed to the client.
    """

    def __init__(
        self,
        *,
        buffer_chars: Optional[int] = None,
        full_buffer_mode: Optional[bool] = None,
        conversation_id: Optional[str] = None,
        request_id: Optional[str] = None,
        user_role: str = "user",
    ):
        settings = get_guardrails_settings()
        self.buffer_chars = buffer_chars if buffer_chars is not None else settings.GUARDRAILS_STREAM_BUFFER_CHARS
        self.full_buffer_mode = (
            full_buffer_mode if full_buffer_mode is not None else settings.GUARDRAILS_STREAM_FULL_BUFFER_FALLBACK
        )
        self.conversation_id = conversation_id
        self.request_id = request_id
        self.user_role = user_role

        self._pending = ""
        self._emitted_total = ""
        self._cancelled = False
        self._triggered_rules: List[str] = []

    def _inspect_and_sanitize_window(self, text: str) -> StreamChunkDecision:
        settings = get_guardrails_settings()
        working = text
        rules: List[str] = []

        # 1. Secret check across combined rolling window
        if settings.GUARDRAILS_SECRET_ENABLED:
            sec = secret_detector.detect(working)
            if sec.has_secrets:
                rules.extend(m.rule_id for m in sec.matches)
                action = GuardrailAction(settings.GUARDRAILS_SECRET_OUTPUT_ACTION.upper())
                if action == GuardrailAction.BLOCK:
                    return StreamChunkDecision(
                        cancelled=True,
                        cancel_reason="Stream terminated due to secret leakage prevention policy.",
                        triggered_rules=rules,
                    )
                working = sec.redacted_text

        # 2. PII check across combined rolling window
        if settings.GUARDRAILS_PII_ENABLED:
            pii = pii_detector.detect(working)
            if pii.has_pii:
                rules.extend(m.rule_id for m in pii.matches)
                action = GuardrailAction(settings.GUARDRAILS_PII_OUTPUT_ACTION.upper())
                if action == GuardrailAction.BLOCK:
                    return StreamChunkDecision(
                        cancelled=True,
                        cancel_reason="Stream terminated due to PII protection policy.",
                        triggered_rules=rules,
                    )
                working = pii.masked_text

        # 3. Content policy check
        if settings.GUARDRAILS_CONTENT_FILTER_ENABLED:
            cf = content_filter.evaluate(working)
            if cf.is_blocked:
                rules.extend(cf.triggered_rule_ids)
                return StreamChunkDecision(
                    cancelled=True,
                    cancel_reason="Stream terminated due to content safety policy.",
                    triggered_rules=rules,
                )

        # 4. Custom output rules
        if settings.GUARDRAILS_CUSTOM_RULES_ENABLED:
            pol = policy_engine.evaluate(working, scope=GuardrailScope.OUTPUT, user_role=self.user_role)
            if pol.action in (GuardrailAction.BLOCK, GuardrailAction.ESCALATE):
                rules.extend(pol.triggered_rule_ids)
                return StreamChunkDecision(
                    cancelled=True,
                    cancel_reason="Stream terminated due to custom output policy.",
                    triggered_rules=rules,
                )
            if pol.action in (GuardrailAction.MASK, GuardrailAction.REDACT):
                working = pol.transformed_text
                rules.extend(pol.triggered_rule_ids)

        return StreamChunkDecision(safe_to_emit=working, cancelled=False, triggered_rules=rules)

    def push_token(self, token: str) -> StreamChunkDecision:
        """Ingest a token into the rolling buffer and emit only validated safe content."""
        if self._cancelled:
            return StreamChunkDecision(cancelled=True, cancel_reason="Stream already cancelled.")

        settings = get_guardrails_settings()
        if not settings.GUARDRAILS_ENABLED or not settings.GUARDRAILS_STREAMING_ENABLED:
            return StreamChunkDecision(safe_to_emit=token)

        self._pending += token

        # Always scan the pending window immediately to catch blocking violations early
        check = self._inspect_and_sanitize_window(self._pending)
        if check.cancelled:
            self._cancelled = True
            self._pending = ""
            self._triggered_rules.extend(check.triggered_rules)
            audit_logger.log_event(
                scope="output",
                action_taken="BLOCK",
                violation_category="streaming_policy_violation",
                severity="CRITICAL",
                triggered_rule_ids=sorted(set(check.triggered_rules)),
                conversation_id=self.conversation_id,
                request_id=self.request_id,
                user_role=self.user_role,
            )
            return check

        self._pending = check.safe_to_emit
        if check.triggered_rules:
            self._triggered_rules.extend(check.triggered_rules)

        if self.full_buffer_mode:
            return StreamChunkDecision(safe_to_emit="", triggered_rules=check.triggered_rules)

        # Hold back `buffer_chars` tail so partial tokens of a secret/PII are never leaked
        if len(self._pending) <= self.buffer_chars:
            return StreamChunkDecision(safe_to_emit="", triggered_rules=check.triggered_rules)

        emit_upto = len(self._pending) - self.buffer_chars
        # Prefer breaking on whitespace boundary so words aren't awkwardly sliced
        ws_pos = self._pending.rfind(" ", 0, emit_upto)
        if ws_pos > 0:
            emit_upto = ws_pos + 1

        to_emit = self._pending[:emit_upto]
        self._pending = self._pending[emit_upto:]
        self._emitted_total += to_emit
        return StreamChunkDecision(safe_to_emit=to_emit, triggered_rules=check.triggered_rules)

    def finalize(self) -> StreamChunkDecision:
        """Validate and flush any remaining buffered characters at end-of-stream."""
        if self._cancelled:
            return StreamChunkDecision(cancelled=True, cancel_reason="Stream cancelled.")

        if not self._pending:
            return StreamChunkDecision(safe_to_emit="")

        check = self._inspect_and_sanitize_window(self._pending)
        if check.cancelled:
            self._cancelled = True
            self._pending = ""
            audit_logger.log_event(
                scope="output",
                action_taken="BLOCK",
                violation_category="streaming_policy_violation",
                severity="CRITICAL",
                triggered_rule_ids=sorted(set(check.triggered_rules)),
                conversation_id=self.conversation_id,
                request_id=self.request_id,
                user_role=self.user_role,
            )
            return check

        final_chunk = check.safe_to_emit
        self._pending = ""
        self._emitted_total += final_chunk

        # Repair unbalanced markdown code fence if stream ended mid-block
        if self._emitted_total.count("```") % 2 != 0:
            final_chunk += "\n```"

        return StreamChunkDecision(safe_to_emit=final_chunk, triggered_rules=check.triggered_rules)
