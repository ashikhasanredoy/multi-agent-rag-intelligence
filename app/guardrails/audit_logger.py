"""
Structured Security Audit Logger & Telemetry Store.
Records all guardrail evaluations and administrative changes while strictly
preventing raw credentials, passwords, private keys, or unmasked PII from
ever being written to logs or statistics.
"""
import hashlib
import json
import threading
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from pydantic import BaseModel, Field

from app.guardrails.config import get_guardrails_settings
from app.utils.logging import logger


# Keys that must NEVER appear with raw values in audit metadata
_FORBIDDEN_METADATA_KEYS = {
    "password", "passwd", "pwd", "secret", "api_key", "apikey", "token",
    "access_token", "refresh_token", "private_key", "ssh_key", "jwt_secret",
    "raw_value", "raw_match", "credential", "authorization", "cookie",
    "credit_card", "card_number", "ssn", "nid", "passport",
}


class AuditEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:12]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    request_id: str = Field(default_factory=lambda: f"req_{uuid.uuid4().hex[:10]}")
    conversation_id_hash: Optional[str] = None
    scope: str = "input"
    triggered_rule_ids: List[str] = Field(default_factory=list)
    violation_category: str = "none"
    severity: str = "LOW"
    action_taken: str = "ALLOW"
    agent_name: Optional[str] = None
    tool_name: Optional[str] = None
    latency_ms: float = 0.0
    user_role: str = "user"
    false_positive: bool = False
    false_positive_reason: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GuardrailsAuditLogger:
    """Thread-safe structured security audit logger with JSONL persistence and metrics."""

    def __init__(self, log_path: Optional[str] = None, max_memory_events: int = 1000):
        settings = get_guardrails_settings()
        self.log_path = Path(log_path or settings.GUARDRAILS_AUDIT_LOG_PATH)
        self._salt = settings.GUARDRAILS_PSEUDONYMIZE_SALT
        self._lock = threading.Lock()
        self._events: Deque[AuditEvent] = deque(maxlen=max_memory_events)
        self._stats = {
            "total_checks": 0,
            "blocked_count": 0,
            "masked_count": 0,
            "redacted_count": 0,
            "warned_count": 0,
            "escalated_count": 0,
            "confirmation_required_count": 0,
            "pii_detections": 0,
            "secret_detections": 0,
            "injection_detections": 0,
            "jailbreak_detections": 0,
            "false_positive_count": 0,
            "total_latency_ms": 0.0,
        }
        self._rule_counts: Counter = Counter()
        self._category_counts: Counter = Counter()
        self._severity_counts: Counter = Counter()

    def pseudonymize(self, identifier: Optional[str]) -> Optional[str]:
        """One-way pseudonymize conversation or user identifiers for privacy-preserving logs."""
        if not identifier:
            return None
        digest = hashlib.sha256(f"{self._salt}:{identifier}".encode("utf-8")).hexdigest()
        return f"anon_{digest[:16]}"

    @classmethod
    def _scrub_metadata(cls, data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Recursively remove any sensitive keys or overly long raw strings from audit metadata."""
        if not data:
            return {}
        scrubbed: Dict[str, Any] = {}
        for k, v in data.items():
            key_lower = str(k).lower()
            if any(bad in key_lower for bad in _FORBIDDEN_METADATA_KEYS):
                scrubbed[k] = "[REDACTED]"
                continue
            if isinstance(v, dict):
                scrubbed[k] = cls._scrub_metadata(v)
            elif isinstance(v, list):
                scrubbed[k] = [
                    cls._scrub_metadata(item) if isinstance(item, dict) else str(item)[:120]
                    for item in v[:20]
                ]
            elif isinstance(v, str):
                scrubbed[k] = v[:200]
            else:
                scrubbed[k] = v
        return scrubbed

    def log_event(
        self,
        *,
        scope: str,
        action_taken: str,
        violation_category: str = "none",
        severity: str = "LOW",
        triggered_rule_ids: Optional[List[str]] = None,
        request_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        tool_name: Optional[str] = None,
        latency_ms: float = 0.0,
        user_role: str = "user",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent:
        settings = get_guardrails_settings()
        event = AuditEvent(
            request_id=request_id or f"req_{uuid.uuid4().hex[:10]}",
            conversation_id_hash=self.pseudonymize(conversation_id),
            scope=scope,
            triggered_rule_ids=list(triggered_rule_ids or []),
            violation_category=violation_category,
            severity=severity,
            action_taken=action_taken,
            agent_name=agent_name,
            tool_name=tool_name,
            latency_ms=round(float(latency_ms), 3),
            user_role=user_role,
            metadata=self._scrub_metadata(metadata),
        )

        with self._lock:
            self._events.append(event)
            self._stats["total_checks"] += 1
            self._stats["total_latency_ms"] += event.latency_ms

            action_up = action_taken.upper()
            if action_up == "BLOCK":
                self._stats["blocked_count"] += 1
            elif action_up == "MASK":
                self._stats["masked_count"] += 1
            elif action_up == "REDACT":
                self._stats["redacted_count"] += 1
            elif action_up == "WARN":
                self._stats["warned_count"] += 1
            elif action_up == "ESCALATE":
                self._stats["escalated_count"] += 1
            elif action_up == "REQUIRE_CONFIRMATION":
                self._stats["confirmation_required_count"] += 1

            cat_low = violation_category.lower()
            if "pii" in cat_low:
                self._stats["pii_detections"] += 1
            if "secret" in cat_low or "credential" in cat_low:
                self._stats["secret_detections"] += 1
            if "injection" in cat_low:
                self._stats["injection_detections"] += 1
            if "jailbreak" in cat_low:
                self._stats["jailbreak_detections"] += 1

            if violation_category and violation_category != "none":
                self._category_counts[violation_category] += 1
            self._severity_counts[severity] += 1
            for rid in event.triggered_rule_ids:
                self._rule_counts[rid] += 1

            if settings.GUARDRAILS_AUDIT_ENABLED:
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(event.model_dump()) + "\n")
                except Exception as e:
                    logger.warning(f"Failed to persist guardrail audit event: {e}")

        if action_taken.upper() in ("BLOCK", "ESCALATE", "REDACT"):
            logger.warning(
                f"[GUARDRAIL:{scope.upper()}] action={action_taken} category={violation_category} "
                f"severity={severity} rules={event.triggered_rule_ids} latency={event.latency_ms}ms"
            )
        return event

    def get_events(
        self,
        limit: int = 50,
        severity: Optional[str] = None,
        category: Optional[str] = None,
        action: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        items.reverse()  # newest first
        filtered = []
        for ev in items:
            if severity and ev.severity.upper() != severity.upper():
                continue
            if category and ev.violation_category.lower() != category.lower():
                continue
            if action and ev.action_taken.upper() != action.upper():
                continue
            if scope and ev.scope.lower() != scope.lower():
                continue
            filtered.append(ev.model_dump())
            if len(filtered) >= limit:
                break
        return filtered

    def record_false_positive(self, event_id: str, reason: str = "") -> bool:
        with self._lock:
            for ev in self._events:
                if ev.event_id == event_id:
                    if not ev.false_positive:
                        ev.false_positive = True
                        ev.false_positive_reason = reason[:200]
                        self._stats["false_positive_count"] += 1
                    return True
        return False

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            total = self._stats["total_checks"]
            avg_latency = round(self._stats["total_latency_ms"] / total, 3) if total > 0 else 0.0
            return {
                **{k: v for k, v in self._stats.items() if k != "total_latency_ms"},
                "avg_latency_ms": avg_latency,
                "rule_activation_counts": dict(self._rule_counts),
                "category_counts": dict(self._category_counts),
                "severity_counts": dict(self._severity_counts),
            }

    def reset_in_memory(self) -> None:
        """Reset in-memory counters and ring buffer (used in tests)."""
        with self._lock:
            self._events.clear()
            for k in self._stats:
                self._stats[k] = 0.0 if isinstance(self._stats[k], float) else 0
            self._rule_counts.clear()
            self._category_counts.clear()
            self._severity_counts.clear()


audit_logger = GuardrailsAuditLogger()
