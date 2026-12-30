"""
Output Quality, Structured Data, Markdown, JSON, and Citation Grounding Validator.
Validates response structure, checks JSON/Pydantic schemas when required, repairs
or flags unbalanced Markdown code fences, and verifies RAG claims and citations
against retrieved evidence.
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Type

from pydantic import BaseModel, ValidationError


@dataclass
class OutputValidationReport:
    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    repaired_text: Optional[str] = None
    verified_sources: List[Any] = field(default_factory=list)
    rejected_sources: List[Any] = field(default_factory=list)
    grounding_score: float = 1.0


_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "have", "were", "been",
    "into", "also", "more", "than", "then", "they", "them", "their", "there",
    "about", "which", "when", "what", "where", "your", "will", "would", "could",
    "should", "does", "done", "based", "using", "under", "policy", "document",
}

_INLINE_DOC_REF_RE = re.compile(r"\b([A-Za-z0-9_\-]+\.(?:pdf|txt|docx|md|csv|json))\b", re.IGNORECASE)
_INLINE_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


class OutputSchemaValidator:
    """Validates output quality, JSON/schema conformance, Markdown balance, and RAG citations."""

    @staticmethod
    def validate_json_output(
        text: str,
        schema_model: Optional[Type[BaseModel]] = None,
        required_fields: Optional[List[str]] = None,
    ) -> OutputValidationReport:
        report = OutputValidationReport()
        stripped = (text or "").strip()
        if not stripped:
            report.is_valid = False
            report.errors.append("empty_json_output")
            return report

        # Support fenced ```json ... ``` blocks
        json_candidate = stripped
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
        if fence_match:
            json_candidate = fence_match.group(1).strip()

        try:
            parsed = json.loads(json_candidate)
        except json.JSONDecodeError as e:
            report.is_valid = False
            report.errors.append(f"invalid_json: {e.msg}")
            return report

        if required_fields and isinstance(parsed, dict):
            missing = [f for f in required_fields if f not in parsed]
            if missing:
                report.is_valid = False
                report.errors.append(f"missing_required_fields: {', '.join(missing)}")

        if schema_model is not None:
            try:
                schema_model.model_validate(parsed)
            except ValidationError as e:
                report.is_valid = False
                report.errors.append(f"schema_validation_failed: {len(e.errors())} error(s)")

        return report

    @staticmethod
    def validate_and_repair_markdown(text: str) -> OutputValidationReport:
        report = OutputValidationReport(repaired_text=text)
        if not text:
            return report
        fence_count = len(re.findall(r"(?m)^\s*```", text))
        if fence_count % 2 != 0:
            report.warnings.append("unbalanced_markdown_code_fence")
            report.repaired_text = text.rstrip() + "\n```"
        return report

    @staticmethod
    def validate_citations_and_grounding(
        answer: str,
        sources: List[Any],
        *,
        retrieved_evidence: Optional[List[Dict[str, Any]]] = None,
        agent_name: Optional[str] = None,
    ) -> OutputValidationReport:
        """
        Verify source structures, prevent fabricated citations, and check
        semantic/lexical grounding of RAG claims against retrieved evidence.
        """
        report = OutputValidationReport()
        valid_source_ids: Set[str] = set()
        valid_filenames: Set[str] = set()
        valid_urls: Set[str] = set()
        evidence_tokens: Set[str] = set()

        for ev in (retrieved_evidence or []):
            if isinstance(ev, dict):
                if ev.get("chunk_id"):
                    valid_source_ids.add(str(ev["chunk_id"]))
                if ev.get("filename"):
                    valid_filenames.add(str(ev["filename"]).lower())
                if ev.get("url"):
                    valid_urls.add(str(ev["url"]).strip())
                content = str(ev.get("content") or ev.get("snippet") or "")
                for tok in re.findall(r"[a-zA-Z0-9]{4,}", content.lower()):
                    if tok not in _STOPWORDS:
                        evidence_tokens.add(tok)

        # 1. Validate citation objects
        for src in (sources or []):
            doc = getattr(src, "document", None) if not isinstance(src, dict) else src.get("document")
            chunk_id = getattr(src, "chunk_id", None) if not isinstance(src, dict) else src.get("chunk_id")
            url = getattr(src, "url", None) if not isinstance(src, dict) else src.get("url")
            snippet = getattr(src, "snippet", None) if not isinstance(src, dict) else src.get("snippet")
            page = getattr(src, "page", None) if not isinstance(src, dict) else src.get("page")

            if not doc or not str(doc).strip():
                report.rejected_sources.append(src)
                report.warnings.append("invalid_citation_missing_document")
                continue

            if page is not None and (not isinstance(page, int) or page < 1):
                report.rejected_sources.append(src)
                report.warnings.append("invalid_citation_page_number")
                continue

            if url and not (
                str(url).startswith("http://")
                or str(url).startswith("https://")
                or str(url).startswith("/documents/file/")
            ):
                report.rejected_sources.append(src)
                report.warnings.append("invalid_citation_url_scheme")
                continue

            # If retrieved_evidence was supplied for RAG, verify chunk_id / filename provenance
            if valid_source_ids and chunk_id and str(chunk_id) not in valid_source_ids:
                report.rejected_sources.append(src)
                report.warnings.append(f"unverified_chunk_id:{chunk_id}")
                continue

            if snippet:
                for tok in re.findall(r"[a-zA-Z0-9]{4,}", str(snippet).lower()):
                    if tok not in _STOPWORDS:
                        evidence_tokens.add(tok)

            report.verified_sources.append(src)
            if doc:
                valid_filenames.add(str(doc).lower())
            if url:
                valid_urls.add(str(url).strip())

        # 2. Detect fabricated document references in answer body (RAG context)
        if agent_name == "rag_agent":
            mentioned_files = {m.lower() for m in _INLINE_DOC_REF_RE.findall(answer or "")}
            for mf in mentioned_files:
                if valid_filenames and mf not in valid_filenames:
                    report.warnings.append(f"unsupported_document_reference:{mf}")

            # Grounding overlap heuristic (token support ratio)
            if evidence_tokens and answer:
                answer_tokens = {
                    t for t in re.findall(r"[a-zA-Z0-9]{4,}", answer.lower()) if t not in _STOPWORDS
                }
                if answer_tokens:
                    overlap = len(answer_tokens.intersection(evidence_tokens))
                    report.grounding_score = round(overlap / max(1, len(answer_tokens)), 3)
                    if report.grounding_score < 0.08 and "[no_relevant_docs]" not in answer.lower():
                        report.warnings.append("low_rag_evidence_grounding")

            if not report.verified_sources and "[no_relevant_docs]" not in (answer or "").lower():
                report.warnings.append("rag_missing_verified_evidence")

        return report


schema_validator = OutputSchemaValidator()
