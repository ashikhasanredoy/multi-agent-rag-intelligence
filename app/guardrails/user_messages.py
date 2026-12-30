"""
User-Facing Security Response System.
Strictly separates internal enforcement/audit metadata from user-facing messages.

NEVER exposes:
  - Internal rule IDs
  - Regex patterns
  - Stack traces or Python exceptions
  - Internal file paths, system prompts, API keys, passwords, raw PII, or configs
"""
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class SecurityStatus(str, Enum):
    ALLOWED = "ALLOWED"
    MASKED = "MASKED"
    BLOCKED = "BLOCKED"
    WARNED = "WARNED"
    REDACTED = "REDACTED"
    RATE_LIMITED = "RATE_LIMITED"
    ACCESS_DENIED = "ACCESS_DENIED"
    INTERRUPTED = "INTERRUPTED"
    REQUIRE_CONFIRMATION = "REQUIRE_CONFIRMATION"
    OUTPUT_REJECTED = "OUTPUT_REJECTED"
    FILE_RESTRICTED = "FILE_RESTRICTED"
    AUTHENTICATION_REQUIRED = "AUTHENTICATION_REQUIRED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class SecurityResponsePayload(BaseModel):
    """Consistent backend-to-frontend response contract (contains zero internal secrets/rule IDs)."""

    status: str
    title: str
    message: str
    security_notice: bool = True
    retry_after: Optional[int] = None
    request_processed: bool = False
    conversation_id: Optional[str] = None
    notice_footer: Optional[str] = None


# Friendly display labels for PII types (never raw values)
_PII_FRIENDLY_LABELS: Dict[str, str] = {
    "email": "email address",
    "bd_phone": "phone number",
    "phone": "phone number",
    "nid": "National ID",
    "passport": "passport number",
    "credit_card": "payment card number",
    "bank_account": "bank account number",
    "iban": "bank account number",
    "tin": "tax ID",
    "ssn": "personal ID",
    "ip_address": "IP address",
    "dob": "date of birth",
    "physical_address": "address",
    "personal_id": "personal identifier",
}


def format_pii_labels(pii_types: Optional[List[str]]) -> str:
    if not pii_types:
        return "sensitive personal information"
    labels: List[str] = []
    for t in pii_types:
        friendly = _PII_FRIENDLY_LABELS.get(t, "personal identifier")
        if friendly not in labels:
            labels.append(friendly)
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def build_security_response(
    *,
    category: str,
    status: SecurityStatus,
    conversation_id: Optional[str] = None,
    retry_after: Optional[int] = None,
    pii_types: Optional[List[str]] = None,
    custom_message: Optional[str] = None,
    request_processed: Optional[bool] = None,
) -> SecurityResponsePayload:
    """
    Build a consistent, professional, non-leaky user-facing SecurityResponsePayload
    from actual backend enforcement outcomes.
    """
    cat = (category or "").lower()

    # 1. PII Auto-Masking (Input)
    if status == SecurityStatus.MASKED:
        label_str = format_pii_labels(pii_types)
        return SecurityResponsePayload(
            status=SecurityStatus.MASKED.value,
            title="Privacy Protection",
            message=(
                f"Your message was processed successfully. "
                f"Your {label_str} was automatically protected before processing."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=True,
            conversation_id=conversation_id,
            notice_footer="Privacy protection applied.",
        )

    # 2. Output PII / Secret Redaction
    if status == SecurityStatus.REDACTED:
        return SecurityResponsePayload(
            status=SecurityStatus.REDACTED.value,
            title="Privacy Protection",
            message="Certain sensitive information was automatically removed to protect privacy.",
            security_notice=True,
            retry_after=None,
            request_processed=True,
            conversation_id=conversation_id,
            notice_footer="Sensitive information redacted.",
        )

    # 3. Rate Limiting
    if status == SecurityStatus.RATE_LIMITED or cat in ("rate_limit", "tool_rate_limit"):
        wait_secs = max(1, int(retry_after or 60))
        return SecurityResponsePayload(
            status=SecurityStatus.RATE_LIMITED.value,
            title="Too Many Requests",
            message=(
                f"You have reached the request limit. "
                f"Please wait {wait_secs} seconds before sending another message."
            ),
            security_notice=True,
            retry_after=wait_secs,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 4. Stream Interruption
    if status == SecurityStatus.INTERRUPTED or cat == "streaming_policy_violation":
        return SecurityResponsePayload(
            status=SecurityStatus.INTERRUPTED.value,
            title="Response Interrupted",
            message=(
                "The generated response was stopped because it contained potentially sensitive information. "
                "No further content was delivered."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 5. Access Denied (RAG / Memory / RBAC)
    if status == SecurityStatus.ACCESS_DENIED or cat in (
        "rag_security",
        "unauthorized_memory_access",
        "unauthorized_admin_access",
    ):
        return SecurityResponsePayload(
            status=SecurityStatus.ACCESS_DENIED.value,
            title="Access Denied",
            message=(
                "You don't have permission to access this resource. "
                "Please contact your administrator if you believe this is an error."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 6. Warned
    if status == SecurityStatus.WARNED:
        return SecurityResponsePayload(
            status=SecurityStatus.WARNED.value,
            title="Security Notice",
            message=custom_message or "Your message contains potentially sensitive content. Please review it before continuing.",
            security_notice=True,
            retry_after=None,
            request_processed=True if request_processed is None else request_processed,
            conversation_id=conversation_id,
        )

    # 7. Require Confirmation
    if status == SecurityStatus.REQUIRE_CONFIRMATION:
        return SecurityResponsePayload(
            status=SecurityStatus.REQUIRE_CONFIRMATION.value,
            title="Confirmation Required",
            message="Please confirm that you want to continue with this action.",
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 8. File Restricted
    if status == SecurityStatus.FILE_RESTRICTED or cat in (
        "file_validation",
        "unsupported_file_type",
        "invalid_mime_type",
        "oversized_upload",
        "malicious_file_metadata",
    ):
        return SecurityResponsePayload(
            status=SecurityStatus.FILE_RESTRICTED.value,
            title="File Restricted",
            message="This file cannot be processed because it does not meet the security requirements.",
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 9. Authentication Required
    if status == SecurityStatus.AUTHENTICATION_REQUIRED:
        return SecurityResponsePayload(
            status=SecurityStatus.AUTHENTICATION_REQUIRED.value,
            title="Authentication Required",
            message="Please sign in to access this feature.",
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 10. Output Rejected
    if status == SecurityStatus.OUTPUT_REJECTED:
        return SecurityResponsePayload(
            status=SecurityStatus.OUTPUT_REJECTED.value,
            title="Response Unavailable",
            message="The response could not be safely generated. Please try rephrasing your request.",
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 11. Internal Error
    if status == SecurityStatus.INTERNAL_ERROR:
        return SecurityResponsePayload(
            status=SecurityStatus.INTERNAL_ERROR.value,
            title="Service Notice",
            message="Something went wrong while processing your request. Please try again later.",
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # 12. Category-specific BLOCK messages
    if "secret" in cat or "credential" in cat:
        return SecurityResponsePayload(
            status=SecurityStatus.BLOCKED.value,
            title="Security Warning",
            message=(
                "Your message contains a potentially sensitive API key or credential. "
                "For your security, this request has been blocked. "
                "Please remove the credential and try again. "
                "If this is a real credential, revoke or rotate it immediately."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    if "injection" in cat:
        return SecurityResponsePayload(
            status=SecurityStatus.BLOCKED.value,
            title="Security Warning",
            message=(
                "Your request contains instructions that attempt to override the system's security policies. "
                "This request cannot be processed. "
                "You can continue with normal questions or educational discussions."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    if "jailbreak" in cat:
        return SecurityResponsePayload(
            status=SecurityStatus.BLOCKED.value,
            title="Request Blocked",
            message=(
                "Your request attempts to bypass the chatbot's security restrictions. "
                "Security policies cannot be disabled through chat messages."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    if cat in ("malicious_input", "unicode_obfuscation", "malicious_html_js", "oversized_payload", "input_validation"):
        return SecurityResponsePayload(
            status=SecurityStatus.BLOCKED.value,
            title="Input Security Warning",
            message=(
                "Your message contains potentially unsafe input. "
                "Please remove the suspicious content and submit your request again."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    if cat in ("content_policy", "toxicity", "illegal_activities", "violence", "self_harm", "sexual_exploitation", "dangerous_instructions"):
        return SecurityResponsePayload(
            status=SecurityStatus.BLOCKED.value,
            title="Request Restricted",
            message=(
                "I can't provide instructions or code for harmful, illegal, or unsafe activities. "
                "I can help you understand prevention, detection, incident response, and defensive security practices."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    if cat in ("unauthorized_tool", "tool_argument_validation", "ssrf_protection", "code_injection", "tool_timeout"):
        return SecurityResponsePayload(
            status=SecurityStatus.BLOCKED.value,
            title="Tool Execution Restricted",
            message="This operation is not permitted. Your request could not be executed.",
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    if cat == "pii_detected":
        return SecurityResponsePayload(
            status=SecurityStatus.BLOCKED.value,
            title="Privacy Protection",
            message=(
                "Your message contains sensitive personal information that cannot be processed under the current privacy policy. "
                "Please remove personal identifiers and try again."
            ),
            security_notice=True,
            retry_after=None,
            request_processed=False,
            conversation_id=conversation_id,
        )

    # Custom policy or fallback
    return SecurityResponsePayload(
        status=SecurityStatus.BLOCKED.value,
        title="Restricted Information",
        message=custom_message or (
            "This request contains information that cannot be shared under the current security policy. "
            "Please contact your administrator for access."
        ),
        security_notice=True,
        retry_after=None,
        request_processed=False,
        conversation_id=conversation_id,
    )
