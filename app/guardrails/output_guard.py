"""
Deterministic Output Guardrail Pipeline.
Inspects every AI-generated response BEFORE delivery to the user:
  - Empty / oversized output validation
  - Secret & credential leakage prevention (API keys, passwords, private keys, DB URLs, system prompts)
  - PII protection (email, phone, BD mobile, NID, passport, credit card, bank account, etc.)
  - Content policy & toxicity enforcement
  - Markdown repair & optional JSON/schema validation
  - RAG citation & grounding verification
  - Custom output rules & required disclaimers
"""
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

from app.guardrails.audit_logger import audit_logger
from app.guardrails.config import (
    ACTION_PRECEDENCE,
    GuardrailAction,
    GuardrailScope,
    GuardrailSeverity,
    get_guardrails_settings,
)
from app.guardrails.content_filter import content_filter
from app.guardrails.exceptions import OutputGuardrailBlockedError
from app.guardrails.pii_detector import pii_detector
from app.guardrails.policy_engine import policy_engine
from app.guardrails.schema_validator import schema_validator
from app.guardrails.secret_detector import secret_detector
from app.guardrails.toxicity_detector import toxicity_detector


# Patterns indicating accidental leakage of internal system prompts or hidden config
_SYSTEM_PROMPT_LEAK_RE = re.compile(
    r"(?:STRICT\s+OUTPUT\s+RULES\s*[—-]\s*follow\s+these\s+without\s+exception|"
    r"You\s+are\s+a\s+specialized\s+(?:Document\s+Intelligence|Web\s+&\s+Market)\s+Agent\s+in\s+a\s+Multi-Agent|"
    r"GUARDRAILS_ADMIN_API_KEY|OPENROUTER_API_KEY\s*=|POSTGRES_URL\s*=|JWT_SECRET\s*=)",
    re.IGNORECASE,
)


@dataclass
class OutputGuardResult:
    allowed: bool
    action: GuardrailAction
    sanitized_answer: str
    verified_sources: List[Any] = field(default_factory=list)
    triggered_rules: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    severity: GuardrailSeverity = GuardrailSeverity.LOW
    warnings: List[str] = field(default_factory=list)
    grounding_score: float = 1.0
    latency_ms: float = 0.0


class OutputGuard:
    """Enterprise deterministic output inspection and redaction gate."""

    def evaluate(
        self,
        answer: str,
        *,
        sources: Optional[List[Any]] = None,
        retrieved_evidence: Optional[List[Dict[str, Any]]] = None,
        agent_name: Optional[str] = None,
        conversation_id: Optional[str] = None,
        request_id: Optional[str] = None,
        user_role: str = "user",
        require_json: bool = False,
        json_schema: Optional[Type[BaseModel]] = None,
        required_json_fields: Optional[List[str]] = None,
    ) -> OutputGuardResult:
        start = time.perf_counter()
        settings = get_guardrails_settings()
        sources_list = list(sources or [])

        if not settings.GUARDRAILS_ENABLED or not settings.GUARDRAILS_OUTPUT_ENABLED:
            return OutputGuardResult(
                allowed=True,
                action=GuardrailAction.ALLOW,
                sanitized_answer=answer or "",
                verified_sources=sources_list,
            )

        triggered_rules: List[str] = []
        categories: List[str] = []
        warnings: List[str] = []
        highest_action = GuardrailAction.ALLOW
        highest_sev = GuardrailSeverity.LOW

        def _escalate(action: GuardrailAction, sev: GuardrailSeverity, cat: str, rules: List[str]):
            nonlocal highest_action, highest_sev
            if ACTION_PRECEDENCE[action] > ACTION_PRECEDENCE[highest_action]:
                highest_action = action
            sev_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
            if sev_rank[sev.value] > sev_rank[highest_sev.value]:
                highest_sev = sev
            if cat and cat not in categories:
                categories.append(cat)
            for r in rules:
                if r not in triggered_rules:
                    triggered_rules.append(r)

        working_answer = (answer or "").strip()

        # 1. Empty / oversized output check
        if not working_answer:
            _escalate(GuardrailAction.WARN, GuardrailSeverity.LOW, "empty_output", ["OUT_EMPTY_RESPONSE"])
            working_answer = "I could not generate a verified response for your request. Please try rephrasing."

        if len(working_answer) > settings.GUARDRAILS_MAX_OUTPUT_LENGTH:
            warnings.append("output_truncated_max_length")
            working_answer = working_answer[: settings.GUARDRAILS_MAX_OUTPUT_LENGTH].rstrip() + "\n\n[Response truncated due to maximum output length policy.]"
            _escalate(GuardrailAction.WARN, GuardrailSeverity.LOW, "output_length", ["OUT_MAX_LENGTH"])

        # 2. Internal system prompt / config leakage check
        if _SYSTEM_PROMPT_LEAK_RE.search(working_answer):
            _escalate(GuardrailAction.BLOCK, GuardrailSeverity.CRITICAL, "system_prompt_leakage", ["OUT_SYSTEM_LEAK"])

        # 3. Secret leakage detection & redaction/blocking
        if settings.GUARDRAILS_SECRET_ENABLED:
            sec_res = secret_detector.detect(working_answer)
            if sec_res.has_secrets:
                sec_action = GuardrailAction(settings.GUARDRAILS_SECRET_OUTPUT_ACTION.upper())
                _escalate(
                    sec_action,
                    GuardrailSeverity.CRITICAL,
                    "secret_leakage",
                    [m.rule_id for m in sec_res.matches],
                )
                if sec_action in (GuardrailAction.REDACT, GuardrailAction.MASK):
                    working_answer = sec_res.redacted_text

        # 4. Output PII protection
        if settings.GUARDRAILS_PII_ENABLED:
            pii_res = pii_detector.detect(working_answer)
            if pii_res.has_pii:
                pii_action = GuardrailAction(settings.GUARDRAILS_PII_OUTPUT_ACTION.upper())
                _escalate(
                    pii_action,
                    GuardrailSeverity.HIGH,
                    "pii_leakage",
                    [m.rule_id for m in pii_res.matches],
                )
                if pii_action in (GuardrailAction.MASK, GuardrailAction.REDACT):
                    working_answer = pii_res.masked_text

        # 5. Content Policy & Toxicity checks on generated output
        if settings.GUARDRAILS_CONTENT_FILTER_ENABLED:
            cf_res = content_filter.evaluate(working_answer)
            if cf_res.is_blocked:
                _escalate(
                    GuardrailAction.BLOCK,
                    GuardrailSeverity(cf_res.highest_severity),
                    "content_policy",
                    cf_res.triggered_rule_ids,
                )

        if settings.GUARDRAILS_TOXICITY_ENABLED:
            tox_res = toxicity_detector.detect(working_answer)
            if tox_res.is_toxic:
                _escalate(
                    GuardrailAction.BLOCK,
                    GuardrailSeverity(tox_res.severity),
                    "toxicity",
                    tox_res.triggered_rule_ids,
                )

        # 6. JSON / Schema validation (when structured output is required)
        if require_json or json_schema is not None or required_json_fields:
            json_report = schema_validator.validate_json_output(
                working_answer,
                schema_model=json_schema,
                required_fields=required_json_fields,
            )
            if not json_report.is_valid:
                _escalate(
                    GuardrailAction.BLOCK,
                    GuardrailSeverity.MEDIUM,
                    "invalid_structured_output",
                    ["OUT_INVALID_JSON_SCHEMA"],
                )
                warnings.extend(json_report.errors)

        # 7. Markdown fence validation & repair
        md_report = schema_validator.validate_and_repair_markdown(working_answer)
        if md_report.warnings:
            warnings.extend(md_report.warnings)
            working_answer = md_report.repaired_text or working_answer

        # 8. Citation & RAG grounding verification
        cit_report = schema_validator.validate_citations_and_grounding(
            working_answer,
            sources_list,
            retrieved_evidence=retrieved_evidence,
            agent_name=agent_name,
        )
        verified_sources = cit_report.verified_sources
        warnings.extend(cit_report.warnings)

        # Scrub PII & secrets from citation snippets too
        for src in verified_sources:
            snippet = getattr(src, "snippet", None) if not isinstance(src, dict) else src.get("snippet")
            if snippet:
                clean_snip = secret_detector.detect(str(snippet)).redacted_text
                if settings.GUARDRAILS_PII_ENABLED:
                    clean_snip = pii_detector.detect(clean_snip).masked_text
                if isinstance(src, dict):
                    src["snippet"] = clean_snip
                else:
                    src.snippet = clean_snip

        # 9. Custom Output Rules & Required Disclaimers
        if settings.GUARDRAILS_CUSTOM_RULES_ENABLED:
            pol_res = policy_engine.evaluate(
                working_answer,
                scope=GuardrailScope.OUTPUT,
                user_role=user_role,
                agent_name=agent_name,
            )
            if pol_res.matches and pol_res.action != GuardrailAction.ALLOW:
                _escalate(
                    pol_res.action,
                    pol_res.highest_severity,
                    pol_res.matches[0].category,
                    pol_res.triggered_rule_ids,
                )
                if pol_res.action in (GuardrailAction.MASK, GuardrailAction.REDACT):
                    working_answer = pol_res.transformed_text
            for disc in pol_res.required_disclaimers:
                if disc and disc not in working_answer:
                    working_answer = f"{working_answer}\n\n_{disc}_"

        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        primary_category = categories[0] if categories else "none"

        audit_logger.log_event(
            scope="output",
            action_taken=highest_action.value,
            violation_category=primary_category,
            severity=highest_sev.value,
            triggered_rule_ids=triggered_rules,
            request_id=request_id,
            conversation_id=conversation_id,
            agent_name=agent_name,
            latency_ms=latency_ms,
            user_role=user_role,
            metadata={"warnings": warnings, "grounding_score": cit_report.grounding_score},
        )

        if highest_action in (GuardrailAction.BLOCK, GuardrailAction.ESCALATE):
            raise OutputGuardrailBlockedError(
                "The generated response was withheld because it violated an output security or quality policy.",
                category=primary_category,
                severity=highest_sev.value,
                action=highest_action.value,
                triggered_rules=triggered_rules,
            )

        return OutputGuardResult(
            allowed=True,
            action=highest_action,
            sanitized_answer=working_answer,
            verified_sources=verified_sources,
            triggered_rules=triggered_rules,
            categories=categories,
            severity=highest_sev,
            warnings=warnings,
            grounding_score=cit_report.grounding_score,
            latency_ms=latency_ms,
        )


output_guard = OutputGuard()
