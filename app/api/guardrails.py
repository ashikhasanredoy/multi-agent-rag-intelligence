"""
Security Dashboard Administration API for Enterprise Guardrails.
Endpoints:
  GET    /guardrails/status
  GET    /guardrails/rules
  POST   /guardrails/rules
  PUT    /guardrails/rules/{rule_id}
  DELETE /guardrails/rules/{rule_id}
  GET    /guardrails/audit
  GET    /guardrails/statistics

All administrative endpoints enforce:
  - Constant-time API key authentication (X-Admin-API-Key)
  - Role-Based Access Control (X-User-Role in configured admin roles)
  - Strict Pydantic v2 request validation
  - Full audit logging of every administrative policy change
"""
import hmac
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

from app.guardrails.audit_logger import audit_logger
from app.guardrails.config import (
    GuardrailAction,
    GuardrailScope,
    GuardrailSeverity,
    get_guardrails_settings,
)
from app.guardrails.policy_engine import PolicyRule, policy_engine

router = APIRouter(prefix="/guardrails", tags=["Guardrails Admin"])


def require_guardrails_admin(
    x_admin_api_key: Optional[str] = Header(default=None, alias="X-Admin-API-Key"),
    x_user_role: Optional[str] = Header(default="user", alias="X-User-Role"),
) -> Dict[str, str]:
    """Enforce administrator authentication and RBAC for guardrail management APIs."""
    settings = get_guardrails_settings()
    role = (x_user_role or "user").strip().lower()

    if role not in settings.admin_roles_set:
        audit_logger.log_event(
            scope="admin",
            action_taken="BLOCK",
            violation_category="unauthorized_admin_access",
            severity="HIGH",
            triggered_rule_ids=["ADMIN_RBAC_DENIED"],
            user_role=role,
        )
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Administrator role is required to access guardrails management.",
        )

    expected_key = settings.GUARDRAILS_ADMIN_API_KEY
    if not x_admin_api_key or not hmac.compare_digest(x_admin_api_key.encode("utf-8"), expected_key.encode("utf-8")):
        audit_logger.log_event(
            scope="admin",
            action_taken="BLOCK",
            violation_category="unauthorized_admin_access",
            severity="HIGH",
            triggered_rule_ids=["ADMIN_AUTH_FAILED"],
            user_role=role,
        )
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Invalid or missing administrator credentials.",
        )

    return {"role": role}


class PolicyRuleUpdateRequest(BaseModel):
    rule_name: Optional[str] = Field(default=None, min_length=2, max_length=128)
    category: Optional[str] = Field(default=None, max_length=64)
    enabled: Optional[bool] = None
    severity: Optional[GuardrailSeverity] = None
    scope: Optional[GuardrailScope] = None
    detection_type: Optional[str] = None
    pattern: Optional[str] = None
    action: Optional[GuardrailAction] = None
    priority: Optional[int] = Field(default=None, ge=1, le=10000)
    description: Optional[str] = Field(default=None, max_length=500)
    allowed_roles: Optional[List[str]] = None
    restricted_agents: Optional[List[str]] = None
    replacement: Optional[str] = None


@router.get("/status")
async def get_guardrails_status(admin: Dict[str, str] = Depends(require_guardrails_admin)):
    """Return safe, non-secret status of all guardrail subsystems and limits."""
    settings = get_guardrails_settings()
    summary = settings.safe_summary()
    summary["active_custom_rules_count"] = len(policy_engine.list_rules())
    return summary


@router.get("/rules")
async def list_guardrail_rules(
    scope: Optional[GuardrailScope] = Query(default=None),
    admin: Dict[str, str] = Depends(require_guardrails_admin),
):
    """List all configured deterministic custom rules sorted by precedence."""
    rules = policy_engine.list_rules(scope=scope)
    return {
        "rules": [r.model_dump(mode="json") for r in rules],
        "total_count": len(rules),
    }


@router.post("/rules", status_code=201)
async def create_guardrail_rule(
    rule: PolicyRule,
    admin: Dict[str, str] = Depends(require_guardrails_admin),
):
    """Create a new custom deterministic guardrail rule."""
    if policy_engine.get_rule(rule.rule_id):
        raise HTTPException(status_code=409, detail=f"Rule '{rule.rule_id}' already exists.")
    try:
        created = policy_engine.add_rule(rule)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid rule pattern or configuration: {str(e)}")

    audit_logger.log_event(
        scope="admin",
        action_taken="ALLOW",
        violation_category="admin_rule_created",
        severity="MEDIUM",
        triggered_rule_ids=[created.rule_id],
        user_role=admin["role"],
        metadata={"operation": "create_rule", "rule_id": created.rule_id, "rule_scope": created.scope.value},
    )
    return created.model_dump(mode="json")


@router.put("/rules/{rule_id}")
async def update_guardrail_rule(
    rule_id: str,
    payload: PolicyRuleUpdateRequest,
    admin: Dict[str, str] = Depends(require_guardrails_admin),
):
    """Update an existing custom guardrail rule."""
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    try:
        updated = policy_engine.update_rule(rule_id, updates)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid rule update: {str(e)}")

    if not updated:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found.")

    audit_logger.log_event(
        scope="admin",
        action_taken="ALLOW",
        violation_category="admin_rule_updated",
        severity="MEDIUM",
        triggered_rule_ids=[rule_id],
        user_role=admin["role"],
        metadata={"operation": "update_rule", "rule_id": rule_id, "fields": list(updates.keys())},
    )
    return updated.model_dump(mode="json")


@router.delete("/rules/{rule_id}")
async def delete_guardrail_rule(
    rule_id: str,
    admin: Dict[str, str] = Depends(require_guardrails_admin),
):
    """Delete a custom guardrail rule."""
    deleted = policy_engine.delete_rule(rule_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found.")

    audit_logger.log_event(
        scope="admin",
        action_taken="ALLOW",
        violation_category="admin_rule_deleted",
        severity="MEDIUM",
        triggered_rule_ids=[rule_id],
        user_role=admin["role"],
        metadata={"operation": "delete_rule", "rule_id": rule_id},
    )
    return {"status": "deleted", "rule_id": rule_id}


@router.get("/audit")
async def get_guardrails_audit_events(
    limit: int = Query(default=50, ge=1, le=500),
    severity: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    action: Optional[str] = Query(default=None),
    scope: Optional[str] = Query(default=None),
    admin: Dict[str, str] = Depends(require_guardrails_admin),
):
    """Query structured security audit logs (credentials and raw PII are never stored)."""
    events = audit_logger.get_events(
        limit=limit,
        severity=severity,
        category=category,
        action=action,
        scope=scope,
    )
    return {"events": events, "count": len(events)}


@router.get("/statistics")
async def get_guardrails_statistics(admin: Dict[str, str] = Depends(require_guardrails_admin)):
    """Return aggregated security incident metrics, rule activation counts, and latency telemetry."""
    return audit_logger.get_statistics()
