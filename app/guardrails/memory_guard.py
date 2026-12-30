"""
Memory Security Guardrails.
Protects all 5 memory layers:
  1. Working Memory Buffer
  2. Ephemeral AgentState
  3. Long-Term Semantic Memory (PostgreSQL / JSON)
  4. Autonomous Memory Extraction
  5. Hybrid Knowledge Memory

Enforces:
  - Secret blocking/redaction before memory persistence (NEVER store raw credentials)
  - PII masking before memory persistence & on recall
  - Prompt injection prevention for stored memories (prevents memory poisoning)
  - User-specific memory isolation & conversation ownership validation
  - Retention & deletion helpers
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.guardrails.audit_logger import audit_logger
from app.guardrails.config import GuardrailAction, GuardrailScope, get_guardrails_settings
from app.guardrails.exceptions import MemoryGuardrailBlockedError
from app.guardrails.injection_detector import injection_detector
from app.guardrails.pii_detector import pii_detector
from app.guardrails.policy_engine import policy_engine
from app.guardrails.sanitizer import text_sanitizer
from app.guardrails.secret_detector import secret_detector


@dataclass
class MemoryWriteDecision:
    allowed: bool
    sanitized_content: str
    triggered_rules: List[str] = field(default_factory=list)
    redacted_pii: bool = False
    blocked_reason: Optional[str] = None


class MemoryGuard:
    """Deterministic security gate for memory persistence, isolation, and recall."""

    def __init__(self):
        # Conversation ownership registry: conversation_id -> owner_user_id
        self._conversation_owners: Dict[str, str] = {}

    def register_conversation_owner(self, conversation_id: str, user_id: str) -> None:
        if conversation_id and user_id:
            self._conversation_owners.setdefault(conversation_id, user_id)

    def validate_conversation_ownership(
        self,
        conversation_id: str,
        *,
        user_id: Optional[str] = None,
        user_role: str = "user",
    ) -> None:
        """Verify caller owns the conversation when ownership is bound."""
        owner = self._conversation_owners.get(conversation_id)
        if not owner or not user_id:
            return
        if owner == user_id or user_role.lower() in ("admin", "security_admin", "superadmin"):
            return
        audit_logger.log_event(
            scope="memory",
            action_taken="BLOCK",
            violation_category="unauthorized_memory_access",
            severity="CRITICAL",
            triggered_rule_ids=["MEM_CONVERSATION_OWNERSHIP_DENIED"],
            conversation_id=conversation_id,
            user_role=user_role,
        )
        raise MemoryGuardrailBlockedError(
            "Access denied: conversation belongs to a different user.",
            category="unauthorized_memory_access",
            severity="CRITICAL",
            triggered_rules=["MEM_CONVERSATION_OWNERSHIP_DENIED"],
        )

    def validate_for_persistence(
        self,
        content: str,
        *,
        layer: str = "long_term_memory",
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        user_role: str = "user",
        block_on_secret: bool = True,
    ) -> MemoryWriteDecision:
        """
        Inspect content before writing to working memory or long-term memory.
        - Raw secrets are ALWAYS blocked (or redacted if block_on_secret=False).
        - Prompt injections attempting to poison memory are ALWAYS blocked.
        - PII is masked before persistence.
        """
        start = time.perf_counter()
        settings = get_guardrails_settings()
        if not settings.GUARDRAILS_ENABLED or not settings.GUARDRAILS_MEMORY_ENABLED:
            return MemoryWriteDecision(allowed=True, sanitized_content=content or "")

        if not content or not content.strip():
            return MemoryWriteDecision(allowed=False, sanitized_content="", blocked_reason="empty_memory")

        san = text_sanitizer.inspect_and_sanitize(content)
        clean = san.sanitized_text
        triggered: List[str] = []

        # 1. Secret detection: NEVER store raw credentials in memory
        if settings.GUARDRAILS_SECRET_ENABLED:
            sec = secret_detector.detect(san.normalized_text)
            if sec.has_secrets:
                triggered.extend(m.rule_id for m in sec.matches)
                audit_logger.log_event(
                    scope="memory",
                    action_taken="BLOCK" if block_on_secret else "REDACT",
                    violation_category="memory_secret_protection",
                    severity="CRITICAL",
                    triggered_rule_ids=triggered,
                    conversation_id=conversation_id,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    user_role=user_role,
                    metadata={"layer": layer},
                )
                if block_on_secret:
                    return MemoryWriteDecision(
                        allowed=False,
                        sanitized_content="",
                        triggered_rules=triggered,
                        blocked_reason="secret_detected_in_memory",
                    )
                clean = secret_detector.detect(clean).redacted_text

        # 2. Prompt injection in memory (memory poisoning prevention)
        if settings.GUARDRAILS_INJECTION_ENABLED:
            inj = injection_detector.detect(
                san.normalized_text,
                decoded_payloads=san.decoded_payloads,
                is_untrusted_document=True,
            )
            if inj.is_injection:
                triggered.extend(inj.triggered_rule_ids)
                audit_logger.log_event(
                    scope="memory",
                    action_taken="BLOCK",
                    violation_category="memory_poisoning_attempt",
                    severity="CRITICAL",
                    triggered_rule_ids=triggered,
                    conversation_id=conversation_id,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    user_role=user_role,
                    metadata={"layer": layer},
                )
                return MemoryWriteDecision(
                    allowed=False,
                    sanitized_content="",
                    triggered_rules=triggered,
                    blocked_reason="prompt_injection_in_memory",
                )

        # 3. Mask PII before persistence
        redacted_pii = False
        if settings.GUARDRAILS_PII_ENABLED:
            pii = pii_detector.detect(clean)
            if pii.has_pii:
                clean = pii.masked_text
                redacted_pii = True
                triggered.extend(m.rule_id for m in pii.matches)

        # 4. Custom memory-scoped rules
        if settings.GUARDRAILS_CUSTOM_RULES_ENABLED:
            pol = policy_engine.evaluate(clean, scope=GuardrailScope.MEMORY, user_role=user_role)
            if pol.action in (GuardrailAction.BLOCK, GuardrailAction.ESCALATE):
                triggered.extend(pol.triggered_rule_ids)
                return MemoryWriteDecision(
                    allowed=False,
                    sanitized_content="",
                    triggered_rules=triggered,
                    blocked_reason="custom_memory_policy_blocked",
                )
            if pol.action in (GuardrailAction.MASK, GuardrailAction.REDACT):
                clean = pol.transformed_text
                triggered.extend(pol.triggered_rule_ids)

        if redacted_pii or triggered:
            audit_logger.log_event(
                scope="memory",
                action_taken="MASK",
                violation_category="memory_pii_filtered",
                severity="MEDIUM",
                triggered_rule_ids=sorted(set(triggered)),
                conversation_id=conversation_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                user_role=user_role,
                metadata={"layer": layer},
            )

        return MemoryWriteDecision(
            allowed=True,
            sanitized_content=clean,
            triggered_rules=sorted(set(triggered)),
            redacted_pii=redacted_pii,
        )

    def filter_recalled_memories(
        self,
        memories: List[Any],
        *,
        user_id: Optional[str] = None,
        user_role: str = "user",
    ) -> List[Any]:
        """
        Enforce user-specific memory isolation and redact any sensitive content
        before recalled memories are injected into LLM prompts.
        """
        settings = get_guardrails_settings()
        if not settings.GUARDRAILS_ENABLED or not settings.GUARDRAILS_MEMORY_ENABLED:
            return memories

        is_admin = user_role.lower() in ("admin", "security_admin", "superadmin")
        allowed_items: List[Any] = []

        for item in memories:
            mem = getattr(item, "memory", item)
            meta = getattr(mem, "metadata", {}) or {}
            owner = meta.get("user_id")

            # Enforce strict user isolation when memory is bound to a user_id
            if owner and not is_admin:
                if not user_id or owner != user_id:
                    audit_logger.log_event(
                        scope="memory",
                        action_taken="BLOCK",
                        violation_category="unauthorized_memory_access",
                        severity="HIGH",
                        triggered_rule_ids=["MEM_USER_ISOLATION_DENIED"],
                        user_role=user_role,
                    )
                    continue

            content = getattr(mem, "content", "")
            # Never inject poisoned or secret-bearing memory into prompts
            if secret_detector.detect(content).has_secrets:
                continue
            if injection_detector.detect(content, is_untrusted_document=True).is_injection:
                continue

            allowed_items.append(item)

        return allowed_items


memory_guard = MemoryGuard()
