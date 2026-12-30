"""
Custom exceptions for the Deterministic Guardrails subsystem.
All exceptions separate internal enforcement telemetry (used only by audit logs)
from safe, non-leaky user-facing response payloads.
"""
from typing import Any, Dict, List, Optional

from app.guardrails.user_messages import SecurityStatus, build_security_response


class GuardrailError(Exception):
    """Base exception for all guardrail enforcement failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "GUARDRAIL_VIOLATION",
        category: str = "security_policy",
        severity: str = "HIGH",
        action: str = "BLOCK",
        triggered_rules: Optional[List[str]] = None,
        http_status: int = 400,
        safe_detail: Optional[str] = None,
        user_status: Optional[str] = None,
        retry_after: Optional[int] = None,
        custom_message: Optional[str] = None,
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.category = category
        self.severity = severity
        self.action = action
        self.triggered_rules = triggered_rules or []
        self.http_status = http_status
        self.safe_detail = safe_detail or message
        self.user_status = user_status or SecurityStatus.BLOCKED.value
        self.retry_after = retry_after
        self.custom_message = custom_message
        self.conversation_id = conversation_id
        self.metadata = metadata or {}

    def to_safe_dict(self, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Return the consistent user-facing response contract.
        NEVER includes internal rule IDs, regex patterns, stack traces, or raw secrets.
        """
        status_enum = SecurityStatus(self.user_status) if self.user_status in SecurityStatus._value2member_map_ else SecurityStatus.BLOCKED
        payload = build_security_response(
            category=self.category,
            status=status_enum,
            conversation_id=conversation_id or self.conversation_id,
            retry_after=self.retry_after,
            custom_message=self.custom_message,
            request_processed=False,
        )
        return payload.model_dump()


class InputGuardrailBlockedError(GuardrailError):
    """Raised when user input violates a blocking guardrail policy."""

    def __init__(self, message: str = "Request blocked by input security policy.", **kwargs: Any):
        kwargs.setdefault("code", "INPUT_GUARDRAIL_BLOCKED")
        kwargs.setdefault("http_status", 400)
        kwargs.setdefault("user_status", SecurityStatus.BLOCKED.value)
        super().__init__(message, **kwargs)


class OutputGuardrailBlockedError(GuardrailError):
    """Raised when an AI-generated response violates a blocking output policy."""

    def __init__(self, message: str = "Response blocked by output safety policy.", **kwargs: Any):
        kwargs.setdefault("code", "OUTPUT_GUARDRAIL_BLOCKED")
        kwargs.setdefault("http_status", 422)
        kwargs.setdefault("user_status", SecurityStatus.OUTPUT_REJECTED.value)
        super().__init__(message, **kwargs)


class ToolGuardrailBlockedError(GuardrailError):
    """Raised when a tool invocation is rejected by tool security guardrails."""

    def __init__(self, message: str = "Tool execution blocked by security policy.", **kwargs: Any):
        kwargs.setdefault("code", "TOOL_GUARDRAIL_BLOCKED")
        kwargs.setdefault("http_status", 403)
        kwargs.setdefault("user_status", SecurityStatus.BLOCKED.value)
        super().__init__(message, **kwargs)


class RAGGuardrailBlockedError(GuardrailError):
    """Raised when document ingestion or retrieval violates RAG security controls."""

    def __init__(self, message: str = "Document operation blocked by RAG security policy.", **kwargs: Any):
        kwargs.setdefault("code", "RAG_GUARDRAIL_BLOCKED")
        kwargs.setdefault("http_status", 403)
        kwargs.setdefault("user_status", SecurityStatus.ACCESS_DENIED.value)
        super().__init__(message, **kwargs)


class MemoryGuardrailBlockedError(GuardrailError):
    """Raised when a memory operation violates isolation, ownership, or content safety."""

    def __init__(self, message: str = "Memory operation blocked by security policy.", **kwargs: Any):
        kwargs.setdefault("code", "MEMORY_GUARDRAIL_BLOCKED")
        kwargs.setdefault("http_status", 403)
        kwargs.setdefault("user_status", SecurityStatus.ACCESS_DENIED.value)
        super().__init__(message, **kwargs)


class RateLimitExceededError(GuardrailError):
    """Raised when a caller or tool exceeds configured rate limits."""

    def __init__(self, message: str = "Rate limit exceeded. Please try again later.", **kwargs: Any):
        kwargs.setdefault("code", "RATE_LIMIT_EXCEEDED")
        kwargs.setdefault("category", "rate_limit")
        kwargs.setdefault("http_status", 429)
        kwargs.setdefault("user_status", SecurityStatus.RATE_LIMITED.value)
        kwargs.setdefault("retry_after", 60)
        super().__init__(message, **kwargs)


class ConfirmationRequiredError(GuardrailError):
    """Raised when a policy requires explicit user confirmation before proceeding."""

    def __init__(self, message: str = "Explicit confirmation required before processing sensitive data.", **kwargs: Any):
        kwargs.setdefault("code", "CONFIRMATION_REQUIRED")
        kwargs.setdefault("action", "REQUIRE_CONFIRMATION")
        kwargs.setdefault("http_status", 409)
        kwargs.setdefault("user_status", SecurityStatus.REQUIRE_CONFIRMATION.value)
        super().__init__(message, **kwargs)


class GuardrailAuthError(GuardrailError):
    """Raised when an unauthenticated or unauthorized caller accesses admin guardrail APIs."""

    def __init__(self, message: str = "Administrator authentication required.", **kwargs: Any):
        kwargs.setdefault("code", "GUARDRAIL_UNAUTHORIZED")
        kwargs.setdefault("category", "access_control")
        kwargs.setdefault("http_status", 401)
        kwargs.setdefault("user_status", SecurityStatus.AUTHENTICATION_REQUIRED.value)
        super().__init__(message, **kwargs)
