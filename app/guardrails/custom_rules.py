"""
Custom Guardrail Rules Management Helpers.
Provides typed constructors for blocked/allowed keywords, regex patterns,
restricted topics, restricted domains, custom PII patterns, role restrictions,
and per-agent restrictions backed by the DeterministicPolicyEngine.
"""
from typing import List, Optional

from app.guardrails.config import GuardrailAction, GuardrailScope, GuardrailSeverity
from app.guardrails.pii_detector import pii_detector
from app.guardrails.policy_engine import DeterministicPolicyEngine, PolicyRule, policy_engine


class CustomRulesManager:
    """High-level helper to manage administrator-defined custom guardrail rules."""

    def __init__(self, engine: Optional[DeterministicPolicyEngine] = None):
        self.engine = engine or policy_engine

    def add_blocked_keyword(
        self,
        rule_id: str,
        keyword: str,
        *,
        scope: GuardrailScope = GuardrailScope.ALL,
        severity: GuardrailSeverity = GuardrailSeverity.HIGH,
        priority: int = 50,
        description: str = "",
    ) -> PolicyRule:
        rule = PolicyRule(
            rule_id=rule_id,
            rule_name=f"Block keyword: {keyword}",
            category="blocked_keyword",
            severity=severity,
            scope=scope,
            detection_type="keyword",
            pattern=keyword,
            action=GuardrailAction.BLOCK,
            priority=priority,
            description=description or f"Blocks occurrence of keyword '{keyword}'.",
        )
        return self.engine.add_rule(rule)

    def add_allowed_keyword(
        self,
        rule_id: str,
        keyword: str,
        *,
        category: str = "blocked_keyword",
        scope: GuardrailScope = GuardrailScope.ALL,
        priority: int = 10,
        description: str = "",
    ) -> PolicyRule:
        rule = PolicyRule(
            rule_id=rule_id,
            rule_name=f"Allow keyword: {keyword}",
            category=category,
            severity=GuardrailSeverity.LOW,
            scope=scope,
            detection_type="keyword",
            pattern=keyword,
            action=GuardrailAction.ALLOW,
            priority=priority,
            description=description or f"Explicitly allows '{keyword}' (higher priority).",
        )
        return self.engine.add_rule(rule)

    def add_regex_rule(
        self,
        rule_id: str,
        rule_name: str,
        pattern: str,
        *,
        action: GuardrailAction = GuardrailAction.BLOCK,
        scope: GuardrailScope = GuardrailScope.ALL,
        severity: GuardrailSeverity = GuardrailSeverity.HIGH,
        priority: int = 50,
        category: str = "custom_regex",
        replacement: Optional[str] = None,
        description: str = "",
    ) -> PolicyRule:
        rule = PolicyRule(
            rule_id=rule_id,
            rule_name=rule_name,
            category=category,
            severity=severity,
            scope=scope,
            detection_type="regex",
            pattern=pattern,
            action=action,
            priority=priority,
            replacement=replacement,
            description=description,
        )
        return self.engine.add_rule(rule)

    def add_custom_pii_pattern(
        self,
        rule_id: str,
        name: str,
        pattern: str,
        *,
        action: GuardrailAction = GuardrailAction.MASK,
        priority: int = 40,
    ) -> PolicyRule:
        pii_detector.register_custom_pattern(name, pattern)
        rule = PolicyRule(
            rule_id=rule_id,
            rule_name=f"Custom PII: {name}",
            category="custom_pii",
            severity=GuardrailSeverity.HIGH,
            scope=GuardrailScope.ALL,
            detection_type="pii",
            pattern=pattern,
            action=action,
            priority=priority,
            replacement=f"[REDACTED_{name.upper()}]",
            description=f"Custom organization PII pattern for {name}.",
        )
        return self.engine.add_rule(rule)

    def add_agent_restriction(
        self,
        rule_id: str,
        restricted_agents: List[str],
        allowed_roles: Optional[List[str]] = None,
        *,
        priority: int = 20,
        description: str = "",
    ) -> PolicyRule:
        rule = PolicyRule(
            rule_id=rule_id,
            rule_name=f"Restrict agents: {', '.join(restricted_agents)}",
            category="agent_restriction",
            severity=GuardrailSeverity.HIGH,
            scope=GuardrailScope.INPUT,
            detection_type="agent_restriction",
            pattern="",
            action=GuardrailAction.BLOCK,
            priority=priority,
            restricted_agents=restricted_agents,
            allowed_roles=allowed_roles,
            description=description,
        )
        return self.engine.add_rule(rule)


custom_rules_manager = CustomRulesManager()
