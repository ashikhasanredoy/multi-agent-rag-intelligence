"""
Centralized configuration for the Enterprise Deterministic Guardrails System.
Uses safe defaults, fail-closed behavior for critical security checks, and
never exposes secret configuration values in public status summaries.
"""
from enum import Enum
from functools import lru_cache
from typing import Any, Dict, List, Set
from pydantic_settings import BaseSettings, SettingsConfigDict


class GuardrailAction(str, Enum):
    ALLOW = "ALLOW"
    WARN = "WARN"
    MASK = "MASK"
    REDACT = "REDACT"
    REQUIRE_CONFIRMATION = "REQUIRE_CONFIRMATION"
    ESCALATE = "ESCALATE"
    BLOCK = "BLOCK"


class GuardrailSeverity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class GuardrailScope(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    TOOL = "tool"
    RAG = "rag"
    MEMORY = "memory"
    ALL = "all"


# Strictness ranking for deterministic tie-breaking when rule priorities match
ACTION_PRECEDENCE: Dict[GuardrailAction, int] = {
    GuardrailAction.ALLOW: 0,
    GuardrailAction.WARN: 1,
    GuardrailAction.MASK: 2,
    GuardrailAction.REDACT: 3,
    GuardrailAction.REQUIRE_CONFIRMATION: 4,
    GuardrailAction.ESCALATE: 5,
    GuardrailAction.BLOCK: 6,
}

SEVERITY_RANK: Dict[GuardrailSeverity, int] = {
    GuardrailSeverity.LOW: 1,
    GuardrailSeverity.MEDIUM: 2,
    GuardrailSeverity.HIGH: 3,
    GuardrailSeverity.CRITICAL: 4,
}


class GuardrailsSettings(BaseSettings):
    # Master switches
    GUARDRAILS_ENABLED: bool = True
    GUARDRAILS_FAIL_CLOSED: bool = True

    # Subsystem switches
    GUARDRAILS_INPUT_ENABLED: bool = True
    GUARDRAILS_OUTPUT_ENABLED: bool = True
    GUARDRAILS_PII_ENABLED: bool = True
    GUARDRAILS_SECRET_ENABLED: bool = True
    GUARDRAILS_INJECTION_ENABLED: bool = True
    GUARDRAILS_JAILBREAK_ENABLED: bool = True
    GUARDRAILS_TOXICITY_ENABLED: bool = True
    GUARDRAILS_CONTENT_FILTER_ENABLED: bool = True
    GUARDRAILS_CUSTOM_RULES_ENABLED: bool = True
    GUARDRAILS_RAG_ENABLED: bool = True
    GUARDRAILS_TOOL_ENABLED: bool = True
    GUARDRAILS_MEMORY_ENABLED: bool = True
    GUARDRAILS_STREAMING_ENABLED: bool = True
    GUARDRAILS_AUDIT_ENABLED: bool = True

    # Default actions per detector
    GUARDRAILS_PII_INPUT_ACTION: str = "MASK"          # ALLOW | MASK | BLOCK | REQUIRE_CONFIRMATION
    GUARDRAILS_PII_OUTPUT_ACTION: str = "MASK"         # MASK | REDACT | BLOCK
    GUARDRAILS_SECRET_INPUT_ACTION: str = "BLOCK"      # BLOCK | REDACT
    GUARDRAILS_SECRET_OUTPUT_ACTION: str = "REDACT"    # REDACT | BLOCK
    GUARDRAILS_INJECTION_ACTION: str = "BLOCK"         # BLOCK | WARN | ESCALATE
    GUARDRAILS_JAILBREAK_ACTION: str = "BLOCK"         # BLOCK | WARN | ESCALATE
    GUARDRAILS_TOXICITY_ACTION: str = "BLOCK"          # BLOCK | WARN
    GUARDRAILS_CONTENT_ACTION: str = "BLOCK"           # BLOCK | WARN | ESCALATE

    # Input & output validation limits
    GUARDRAILS_MAX_INPUT_LENGTH: int = 16000
    GUARDRAILS_MAX_OUTPUT_LENGTH: int = 32000
    GUARDRAILS_MAX_CONVERSATION_TURNS: int = 50
    GUARDRAILS_MAX_REPETITION_RUN: int = 40
    GUARDRAILS_MAX_TOKEN_REPETITION: int = 16
    GUARDRAILS_MAX_UPLOAD_SIZE_MB: int = 50
    GUARDRAILS_ALLOWED_EXTENSIONS: str = ".pdf,.docx,.txt,.md,.markdown,.csv,.json"
    GUARDRAILS_ALLOWED_MIME_TYPES: str = (
        "application/pdf,text/plain,text/markdown,text/csv,application/json,"
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document,"
        "application/octet-stream"
    )

    # Rate limits
    GUARDRAILS_RATE_LIMIT_ENABLED: bool = True
    GUARDRAILS_RATE_LIMIT_REQUESTS: int = 60
    GUARDRAILS_RATE_LIMIT_WINDOW_SECONDS: int = 60

    # Tool execution controls
    GUARDRAILS_TOOL_TIMEOUT_SECONDS: float = 15.0
    GUARDRAILS_TOOL_RATE_LIMIT_PER_MIN: int = 60
    GUARDRAILS_ALLOWED_TOOLS: str = "search_tool,finance_tool,retrieval_tool,code_tool"
    GUARDRAILS_BLOCKED_DOMAINS: str = "localhost,127.0.0.1,0.0.0.0,169.254.169.254,metadata.google.internal"

    # Streaming buffer configuration
    GUARDRAILS_STREAM_BUFFER_CHARS: int = 160
    GUARDRAILS_STREAM_FULL_BUFFER_FALLBACK: bool = False

    # Optional secondary LLM classification (never overrides deterministic rules)
    GUARDRAILS_ENABLE_LLM_SECONDARY_CHECK: bool = False

    # Persistence & Audit
    GUARDRAILS_AUDIT_LOG_PATH: str = "./data/guardrails_audit.jsonl"
    GUARDRAILS_CUSTOM_RULES_PATH: str = "./data/guardrails_rules.json"
    GUARDRAILS_PSEUDONYMIZE_SALT: str = "guardrails-pseudonym-salt-v1"

    # Admin Dashboard API Authentication (NEVER exposed via API)
    GUARDRAILS_ADMIN_API_KEY: str = "guardrails-admin-dev-key-change-in-prod"
    GUARDRAILS_ADMIN_ROLES: str = "admin,security_admin,superadmin"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_extensions_set(self) -> Set[str]:
        return {ext.strip().lower() for ext in self.GUARDRAILS_ALLOWED_EXTENSIONS.split(",") if ext.strip()}

    @property
    def allowed_mime_types_set(self) -> Set[str]:
        return {m.strip().lower() for m in self.GUARDRAILS_ALLOWED_MIME_TYPES.split(",") if m.strip()}

    @property
    def allowed_tools_set(self) -> Set[str]:
        return {t.strip().lower() for t in self.GUARDRAILS_ALLOWED_TOOLS.split(",") if t.strip()}

    @property
    def blocked_domains_set(self) -> Set[str]:
        return {d.strip().lower() for d in self.GUARDRAILS_BLOCKED_DOMAINS.split(",") if d.strip()}

    @property
    def admin_roles_set(self) -> Set[str]:
        return {r.strip().lower() for r in self.GUARDRAILS_ADMIN_ROLES.split(",") if r.strip()}

    def safe_summary(self) -> Dict[str, Any]:
        """Return a safe, non-secret summary of guardrail configuration."""
        return {
            "enabled": self.GUARDRAILS_ENABLED,
            "fail_closed": self.GUARDRAILS_FAIL_CLOSED,
            "subsystems": {
                "input": self.GUARDRAILS_INPUT_ENABLED,
                "output": self.GUARDRAILS_OUTPUT_ENABLED,
                "pii": self.GUARDRAILS_PII_ENABLED,
                "secret": self.GUARDRAILS_SECRET_ENABLED,
                "injection": self.GUARDRAILS_INJECTION_ENABLED,
                "jailbreak": self.GUARDRAILS_JAILBREAK_ENABLED,
                "toxicity": self.GUARDRAILS_TOXICITY_ENABLED,
                "content_filter": self.GUARDRAILS_CONTENT_FILTER_ENABLED,
                "custom_rules": self.GUARDRAILS_CUSTOM_RULES_ENABLED,
                "rag": self.GUARDRAILS_RAG_ENABLED,
                "tool": self.GUARDRAILS_TOOL_ENABLED,
                "memory": self.GUARDRAILS_MEMORY_ENABLED,
                "streaming": self.GUARDRAILS_STREAMING_ENABLED,
                "audit": self.GUARDRAILS_AUDIT_ENABLED,
            },
            "policies": {
                "pii_input_action": self.GUARDRAILS_PII_INPUT_ACTION,
                "pii_output_action": self.GUARDRAILS_PII_OUTPUT_ACTION,
                "secret_input_action": self.GUARDRAILS_SECRET_INPUT_ACTION,
                "secret_output_action": self.GUARDRAILS_SECRET_OUTPUT_ACTION,
                "injection_action": self.GUARDRAILS_INJECTION_ACTION,
                "jailbreak_action": self.GUARDRAILS_JAILBREAK_ACTION,
            },
            "limits": {
                "max_input_length": self.GUARDRAILS_MAX_INPUT_LENGTH,
                "max_output_length": self.GUARDRAILS_MAX_OUTPUT_LENGTH,
                "max_conversation_turns": self.GUARDRAILS_MAX_CONVERSATION_TURNS,
                "max_repetition_run": self.GUARDRAILS_MAX_REPETITION_RUN,
                "max_token_repetition": self.GUARDRAILS_MAX_TOKEN_REPETITION,
                "max_upload_size_mb": self.GUARDRAILS_MAX_UPLOAD_SIZE_MB,
                "rate_limit_requests": self.GUARDRAILS_RATE_LIMIT_REQUESTS,
                "rate_limit_window_seconds": self.GUARDRAILS_RATE_LIMIT_WINDOW_SECONDS,
                "tool_timeout_seconds": self.GUARDRAILS_TOOL_TIMEOUT_SECONDS,
            },
        }


@lru_cache()
def get_guardrails_settings() -> GuardrailsSettings:
    return GuardrailsSettings()
