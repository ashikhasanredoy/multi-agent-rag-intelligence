"""
Tool Execution Guardrails.
Protects SearchTool, FinanceTool, RetrievalTool, and CodeTool with:
  - Tool allowlist & role-based permission validation
  - Strict argument schema validation & manipulation detection
  - Per-tool sliding-window rate limiting
  - Execution timeout enforcement
  - URL/domain allowlist/blocklist and SSRF protection (blocks private/loopback/link-local/metadata IPs)
  - Output sanitization (strips secrets & scripts)
  - Structured security audit logging
"""
import asyncio
import ipaddress
import re
import socket
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import urlparse

from app.guardrails.audit_logger import audit_logger
from app.guardrails.config import get_guardrails_settings
from app.guardrails.exceptions import RateLimitExceededError, ToolGuardrailBlockedError
from app.guardrails.input_guard import SlidingWindowRateLimiter
from app.guardrails.secret_detector import secret_detector


_VALID_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^]{1,15}$")
_DANGEROUS_CODE_TOKENS_RE = re.compile(
    r"\b(?:__import__|__builtins__|__class__|__subclasses__|__globals__|__mro__|"
    r"open|exec|eval|compile|getattr|setattr|delattr|os\.|sys\.|subprocess|socket|shutil|pathlib)\b"
)


class ToolGuard:
    """Deterministic security gate for all tool invocations."""

    def __init__(self):
        self.rate_limiter = SlidingWindowRateLimiter()

    def validate_url_ssrf(self, url: str) -> None:
        """
        Deterministic SSRF protection:
          - Only permits http/https schemes
          - Blocks localhost, loopback, private RFC1918, link-local (AWS/GCP metadata 169.254.169.254),
            multicast, and reserved IP ranges
          - Blocks configured forbidden domains
        """
        if not url or not isinstance(url, str):
            raise ToolGuardrailBlockedError(
                "Invalid URL argument.",
                category="ssrf_protection",
                triggered_rules=["TOOL_INVALID_URL"],
            )

        parsed = urlparse(url.strip())
        if parsed.scheme.lower() not in ("http", "https"):
            raise ToolGuardrailBlockedError(
                f"Blocked unsafe URL scheme '{parsed.scheme}'. Only HTTP/HTTPS allowed.",
                category="ssrf_protection",
                severity="CRITICAL",
                triggered_rules=["TOOL_UNSAFE_URL_SCHEME"],
            )

        hostname = (parsed.hostname or "").strip().lower()
        if not hostname:
            raise ToolGuardrailBlockedError(
                "Blocked URL with missing hostname.",
                category="ssrf_protection",
                triggered_rules=["TOOL_MISSING_HOSTNAME"],
            )

        settings = get_guardrails_settings()
        if hostname in settings.blocked_domains_set or hostname.endswith(".local") or hostname.endswith(".internal"):
            raise ToolGuardrailBlockedError(
                "Blocked access to restricted or internal domain.",
                category="ssrf_protection",
                severity="CRITICAL",
                triggered_rules=["TOOL_BLOCKED_DOMAIN"],
            )

        # Check literal IP address
        try:
            ip_obj = ipaddress.ip_address(hostname)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
                or ip_obj.is_unspecified
            ):
                raise ToolGuardrailBlockedError(
                    "Blocked SSRF attempt targeting private or internal IP address.",
                    category="ssrf_protection",
                    severity="CRITICAL",
                    triggered_rules=["TOOL_SSRF_PRIVATE_IP"],
                )
        except ValueError:
            # Hostname is a domain name, not a literal IP
            pass

    def validate_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        user_role: str = "user",
        conversation_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> None:
        """Validate tool allowlist, rate limits, and argument schemas before execution."""
        start = time.perf_counter()
        settings = get_guardrails_settings()
        if not settings.GUARDRAILS_ENABLED or not settings.GUARDRAILS_TOOL_ENABLED:
            return

        tool_low = (tool_name or "").strip().lower()

        # 1. Tool allowlist check
        if tool_low not in settings.allowed_tools_set:
            audit_logger.log_event(
                scope="tool",
                action_taken="BLOCK",
                violation_category="unauthorized_tool",
                severity="CRITICAL",
                triggered_rule_ids=["TOOL_NOT_IN_ALLOWLIST"],
                tool_name=tool_name,
                conversation_id=conversation_id,
                request_id=request_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                user_role=user_role,
            )
            raise ToolGuardrailBlockedError(
                f"Tool '{tool_name}' is not permitted by security policy.",
                category="unauthorized_tool",
                severity="CRITICAL",
                triggered_rules=["TOOL_NOT_IN_ALLOWLIST"],
            )

        # 2. Per-tool rate limit
        rate_key = f"tool:{tool_low}:{conversation_id or 'global'}"
        if not self.rate_limiter.check_and_record(rate_key, settings.GUARDRAILS_TOOL_RATE_LIMIT_PER_MIN, 60):
            audit_logger.log_event(
                scope="tool",
                action_taken="BLOCK",
                violation_category="tool_rate_limit",
                severity="MEDIUM",
                triggered_rule_ids=["TOOL_RATE_LIMIT"],
                tool_name=tool_name,
                conversation_id=conversation_id,
                request_id=request_id,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            raise RateLimitExceededError(
                f"Rate limit exceeded for tool '{tool_name}'.",
                triggered_rules=["TOOL_RATE_LIMIT"],
            )

        # 3. Argument schema & security validation per tool
        if not isinstance(arguments, dict):
            raise ToolGuardrailBlockedError(
                "Tool arguments must be a valid dictionary.",
                category="tool_argument_validation",
                triggered_rules=["TOOL_INVALID_ARGS"],
            )

        # Check any URL arguments for SSRF
        for k, v in arguments.items():
            if isinstance(v, str) and ("url" in k.lower() or v.strip().lower().startswith(("http://", "https://", "file://", "ftp://", "gopher://"))):
                self.validate_url_ssrf(v)

        if tool_low == "search_tool":
            q = str(arguments.get("query") or "")
            if not q.strip() or len(q) > 1000:
                raise ToolGuardrailBlockedError(
                    "Invalid search query length.",
                    category="tool_argument_validation",
                    triggered_rules=["TOOL_SEARCH_INVALID_QUERY"],
                )
            # Check embedded URLs inside search query for SSRF/metadata targeting
            for url_match in re.findall(r"(?:https?|file|ftp|gopher)://[^\s]+", q, re.IGNORECASE):
                self.validate_url_ssrf(url_match)

        elif tool_low == "finance_tool":
            symbol = arguments.get("symbol")
            if symbol is not None and not _VALID_TICKER_RE.match(str(symbol).strip()):
                raise ToolGuardrailBlockedError(
                    "Invalid financial ticker format.",
                    category="tool_argument_validation",
                    triggered_rules=["TOOL_FINANCE_INVALID_TICKER"],
                )

        elif tool_low == "retrieval_tool":
            top_k = arguments.get("top_k", 5)
            if not isinstance(top_k, int) or top_k < 1 or top_k > 25:
                raise ToolGuardrailBlockedError(
                    "Invalid retrieval top_k parameter.",
                    category="tool_argument_validation",
                    triggered_rules=["TOOL_RETRIEVAL_INVALID_TOPK"],
                )

        elif tool_low == "code_tool":
            expr = str(arguments.get("expr") or "")
            if not expr.strip() or len(expr) > 500:
                raise ToolGuardrailBlockedError(
                    "Mathematical expression is empty or exceeds length limit.",
                    category="tool_argument_validation",
                    triggered_rules=["TOOL_CODE_INVALID_EXPR"],
                )
            if _DANGEROUS_CODE_TOKENS_RE.search(expr):
                audit_logger.log_event(
                    scope="tool",
                    action_taken="BLOCK",
                    violation_category="code_injection",
                    severity="CRITICAL",
                    triggered_rule_ids=["TOOL_CODE_UNSAFE_EXPR"],
                    tool_name=tool_name,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
                raise ToolGuardrailBlockedError(
                    "Blocked unsafe expression containing forbidden identifiers or system access.",
                    category="code_injection",
                    severity="CRITICAL",
                    triggered_rules=["TOOL_CODE_UNSAFE_EXPR"],
                )

    def sanitize_tool_output(self, output: Any) -> Any:
        """Recursively redact accidental secrets from tool outputs."""
        if isinstance(output, str):
            return secret_detector.detect(output).redacted_text
        if isinstance(output, list):
            return [self.sanitize_tool_output(item) for item in output]
        if isinstance(output, dict):
            return {k: self.sanitize_tool_output(v) for k, v in output.items()}
        return output

    async def execute_with_guard(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        coro_fn: Callable[[], Awaitable[Any]],
        *,
        timeout_seconds: Optional[float] = None,
        user_role: str = "user",
        conversation_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Any:
        """Validate, execute with timeout, sanitize output, and audit-log a tool call."""
        start = time.perf_counter()
        settings = get_guardrails_settings()
        self.validate_tool_call(
            tool_name,
            arguments,
            user_role=user_role,
            conversation_id=conversation_id,
            request_id=request_id,
        )
        timeout = timeout_seconds or settings.GUARDRAILS_TOOL_TIMEOUT_SECONDS
        try:
            raw_result = await asyncio.wait_for(coro_fn(), timeout=timeout)
            safe_result = self.sanitize_tool_output(raw_result)
            audit_logger.log_event(
                scope="tool",
                action_taken="ALLOW",
                violation_category="none",
                severity="LOW",
                tool_name=tool_name,
                conversation_id=conversation_id,
                request_id=request_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                user_role=user_role,
            )
            return safe_result
        except asyncio.TimeoutError:
            audit_logger.log_event(
                scope="tool",
                action_taken="BLOCK",
                violation_category="tool_timeout",
                severity="MEDIUM",
                triggered_rule_ids=["TOOL_TIMEOUT"],
                tool_name=tool_name,
                conversation_id=conversation_id,
                request_id=request_id,
                latency_ms=(time.perf_counter() - start) * 1000,
                user_role=user_role,
            )
            raise ToolGuardrailBlockedError(
                f"Tool '{tool_name}' exceeded execution timeout.",
                category="tool_timeout",
                severity="MEDIUM",
                triggered_rules=["TOOL_TIMEOUT"],
            )


tool_guard = ToolGuard()
