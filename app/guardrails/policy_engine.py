"""
Deterministic Custom Policy Engine.
Supports prioritized, scope-aware security rules with explicit conflict resolution,
pre-compiled regex caching, JSON persistence, and zero LLM override capability.
"""
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern

from pydantic import BaseModel, Field

from app.guardrails.config import (
    ACTION_PRECEDENCE,
    SEVERITY_RANK,
    GuardrailAction,
    GuardrailScope,
    GuardrailSeverity,
    get_guardrails_settings,
)
from app.utils.logging import logger


class PolicyRule(BaseModel):
    rule_id: str = Field(..., min_length=2, max_length=64)
    rule_name: str = Field(..., min_length=2, max_length=128)
    category: str = Field(default="custom_policy", max_length=64)
    enabled: bool = True
    severity: GuardrailSeverity = GuardrailSeverity.MEDIUM
    scope: GuardrailScope = GuardrailScope.ALL
    detection_type: str = Field(
        default="keyword",
        description="keyword | regex | topic | domain | pii | role_restriction | agent_restriction | disclaimer",
    )
    pattern: str = Field(default="", description="Keyword, regex pattern, domain, or disclaimer text.")
    action: GuardrailAction = GuardrailAction.BLOCK
    priority: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="Lower integer = higher priority (1 is highest precedence).",
    )
    description: str = Field(default="", max_length=500)
    allowed_roles: Optional[List[str]] = None
    restricted_agents: Optional[List[str]] = None
    replacement: Optional[str] = None
    custom_message: Optional[str] = Field(default=None, max_length=400)


class RuleMatch(BaseModel):
    rule_id: str
    rule_name: str
    category: str
    severity: GuardrailSeverity
    action: GuardrailAction
    priority: int
    matched_text_preview: Optional[str] = None
    description: str = ""
    replacement: Optional[str] = None
    custom_message: Optional[str] = None


class PolicyEvaluationResult(BaseModel):
    action: GuardrailAction = GuardrailAction.ALLOW
    highest_severity: GuardrailSeverity = GuardrailSeverity.LOW
    matches: List[RuleMatch] = Field(default_factory=list)
    triggered_rule_ids: List[str] = Field(default_factory=list)
    transformed_text: str = ""
    required_disclaimers: List[str] = Field(default_factory=list)
    custom_message: Optional[str] = None


class DeterministicPolicyEngine:
    """
    Deterministic rule engine with explicit precedence and conflict resolution:
      1. Rules are evaluated in ascending order of `priority` (lower number = higher precedence).
      2. If multiple rules match at the same priority, the stricter action wins:
         BLOCK > ESCALATE > REQUIRE_CONFIRMATION > REDACT > MASK > WARN > ALLOW.
      3. An explicit `ALLOW` rule with strictly higher priority (lower integer) can whitelist
         false-positive matches from lower-priority rules of the same category.
      4. Regex patterns are compiled once and cached.
    """

    def __init__(self, rules_path: Optional[str] = None, persist: bool = True):
        settings = get_guardrails_settings()
        self.rules_path = Path(rules_path or settings.GUARDRAILS_CUSTOM_RULES_PATH)
        self._persist = persist
        self._lock = threading.RLock()
        self._rules: Dict[str, PolicyRule] = {}
        self._compiled_cache: Dict[str, Pattern] = {}
        if self._persist:
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self.rules_path.exists():
            return
        try:
            raw = json.loads(self.rules_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    rule = PolicyRule(**item)
                    self._register_unlocked(rule)
        except Exception as e:
            logger.warning(f"Failed to load custom guardrail rules from {self.rules_path}: {e}")

    def _save_to_disk(self) -> None:
        if not self._persist:
            return
        try:
            self.rules_path.parent.mkdir(parents=True, exist_ok=True)
            data = [r.model_dump(mode="json") for r in self._rules.values()]
            self.rules_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to persist custom guardrail rules: {e}")

    def _compile_pattern(self, rule: PolicyRule) -> Optional[Pattern]:
        if not rule.pattern:
            return None
        if rule.detection_type in ("regex", "pii"):
            return re.compile(rule.pattern, re.IGNORECASE)
        if rule.detection_type in ("keyword", "topic", "domain"):
            escaped = re.escape(rule.pattern.strip())
            if rule.detection_type == "keyword" and re.match(r"^\w+$", rule.pattern.strip()):
                return re.compile(rf"\b{escaped}\b", re.IGNORECASE)
            return re.compile(escaped, re.IGNORECASE)
        return None

    def _register_unlocked(self, rule: PolicyRule) -> None:
        compiled = self._compile_pattern(rule)
        self._rules[rule.rule_id] = rule
        if compiled is not None:
            self._compiled_cache[rule.rule_id] = compiled
        else:
            self._compiled_cache.pop(rule.rule_id, None)

    def add_rule(self, rule: PolicyRule) -> PolicyRule:
        with self._lock:
            self._register_unlocked(rule)
            self._save_to_disk()
            return rule

    def update_rule(self, rule_id: str, updates: Dict[str, Any]) -> Optional[PolicyRule]:
        with self._lock:
            existing = self._rules.get(rule_id)
            if not existing:
                return None
            merged = existing.model_dump()
            merged.update({k: v for k, v in updates.items() if k != "rule_id"})
            updated = PolicyRule(**merged)
            self._register_unlocked(updated)
            self._save_to_disk()
            return updated

    def delete_rule(self, rule_id: str) -> bool:
        with self._lock:
            if rule_id in self._rules:
                del self._rules[rule_id]
                self._compiled_cache.pop(rule_id, None)
                self._save_to_disk()
                return True
            return False

    def get_rule(self, rule_id: str) -> Optional[PolicyRule]:
        with self._lock:
            return self._rules.get(rule_id)

    def list_rules(self, scope: Optional[GuardrailScope] = None) -> List[PolicyRule]:
        with self._lock:
            rules = list(self._rules.values())
        if scope and scope != GuardrailScope.ALL:
            rules = [r for r in rules if r.scope in (scope, GuardrailScope.ALL)]
        rules.sort(key=lambda r: (r.priority, -ACTION_PRECEDENCE[r.action], r.rule_id))
        return rules

    def evaluate(
        self,
        text: str,
        *,
        scope: GuardrailScope,
        user_role: str = "user",
        agent_name: Optional[str] = None,
    ) -> PolicyEvaluationResult:
        """Deterministically evaluate all active rules matching scope/role/agent."""
        rules = self.list_rules(scope=scope)
        matches: List[RuleMatch] = []
        disclaimers: List[str] = []
        transformed = text
        user_role_low = (user_role or "user").lower()

        for rule in rules:
            if not rule.enabled:
                continue

            # Role-based bypass: if rule specifies allowed_roles and caller is in allowed_roles, skip restriction
            if rule.allowed_roles:
                allowed_low = {r.lower() for r in rule.allowed_roles}
                if user_role_low in allowed_low and rule.detection_type != "role_restriction":
                    continue

            # Agent-specific restriction check
            if rule.detection_type == "agent_restriction":
                if agent_name and rule.restricted_agents and agent_name in rule.restricted_agents:
                    if not rule.allowed_roles or user_role_low not in {r.lower() for r in rule.allowed_roles}:
                        matches.append(
                            RuleMatch(
                                rule_id=rule.rule_id,
                                rule_name=rule.rule_name,
                                category=rule.category,
                                severity=rule.severity,
                                action=rule.action,
                                priority=rule.priority,
                                description=rule.description,
                            )
                        )
                continue

            # Role restriction check
            if rule.detection_type == "role_restriction":
                if rule.pattern and user_role_low == rule.pattern.strip().lower():
                    matches.append(
                        RuleMatch(
                            rule_id=rule.rule_id,
                            rule_name=rule.rule_name,
                            category=rule.category,
                            severity=rule.severity,
                            action=rule.action,
                            priority=rule.priority,
                            description=rule.description,
                        )
                    )
                continue

            # Required disclaimer rule (output scope)
            if rule.detection_type == "disclaimer":
                if scope == GuardrailScope.OUTPUT and rule.pattern:
                    if rule.replacement and rule.replacement.lower() in text.lower():
                        disclaimers.append(rule.pattern)
                    elif not rule.replacement:
                        disclaimers.append(rule.pattern)
                continue

            compiled = self._compiled_cache.get(rule.rule_id)
            if compiled is None:
                continue

            m = compiled.search(transformed)
            if m:
                matches.append(
                    RuleMatch(
                        rule_id=rule.rule_id,
                        rule_name=rule.rule_name,
                        category=rule.category,
                        severity=rule.severity,
                        action=rule.action,
                        priority=rule.priority,
                        matched_text_preview=f"<len:{len(m.group(0))}>",
                        description=rule.description,
                        replacement=rule.replacement,
                        custom_message=rule.custom_message,
                    )
                )
                if rule.action in (GuardrailAction.MASK, GuardrailAction.REDACT):
                    repl = rule.replacement or f"[REDACTED_{rule.category.upper()}]"
                    transformed = compiled.sub(repl, transformed)

        if not matches:
            return PolicyEvaluationResult(
                action=GuardrailAction.ALLOW,
                highest_severity=GuardrailSeverity.LOW,
                matches=[],
                triggered_rule_ids=[],
                transformed_text=transformed,
                required_disclaimers=disclaimers,
            )

        # Conflict resolution:
        # Sort by (priority ascending, action strictness descending, severity descending)
        matches.sort(
            key=lambda x: (
                x.priority,
                -ACTION_PRECEDENCE[x.action],
                -SEVERITY_RANK[x.severity],
                x.rule_id,
            )
        )

        # Top-priority match determines final action; if an ALLOW rule has strictly higher priority
        # than all other matches, it explicitly permits the request.
        winning_match = matches[0]
        final_action = winning_match.action

        # If winning rule is ALLOW, filter out lower-priority rules of the same category
        if final_action == GuardrailAction.ALLOW:
            other_matches = [m for m in matches[1:] if m.category != winning_match.category]
            if other_matches:
                final_action = other_matches[0].action

        highest_sev = max(matches, key=lambda x: SEVERITY_RANK[x.severity]).severity
        return PolicyEvaluationResult(
            action=final_action,
            highest_severity=highest_sev,
            matches=matches,
            triggered_rule_ids=[m.rule_id for m in matches],
            transformed_text=transformed,
            required_disclaimers=disclaimers,
            custom_message=winning_match.custom_message,
        )


policy_engine = DeterministicPolicyEngine()
