from enum import Enum
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field
from datetime import datetime


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ChatMessage(BaseModel):
    role: MessageRole
    content: str
    agent: Optional[str] = None
    created_at: Optional[datetime] = Field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional conversation identifier. If omitted, a new conversation context is generated."
    )
    message: str = Field(..., min_length=1, description="The user's query or prompt message.")
    stream: bool = Field(default=False, description="Whether to stream the assistant's response.")
    history: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional prior conversation history turns to guarantee memory continuity across app restarts."
    )


AgentType = Literal[
    "document_rag",
    "finance_market",
    "product_search",
    "web_search",
    "general_chat",
    "code_execution"
]


class SourceCitation(BaseModel):
    document: str = Field(..., description="Filename, company ticker, or page title.")
    source_type: Optional[str] = Field(default="document", description="document | web | finance | product")
    page: Optional[int] = Field(default=None, description="Page number of the reference if applicable.")
    chunk_id: Optional[str] = Field(default=None, description="Unique chunk reference.")
    score: Optional[float] = Field(default=None, description="Relevance / confidence score.")
    snippet: Optional[str] = Field(default=None, description="Brief snippet excerpt.")
    url: Optional[str] = Field(default=None, description="Direct URL to external website or document link.")
    retrieved_at: Optional[str] = Field(default=None, description="ISO timestamp of when evidence was fetched.")


class RoutingDecision(BaseModel):
    intent: str = Field(..., description="Classified intent (DOCUMENT_RAG, FINANCE_MARKET, PRODUCT_SEARCH, WEB_SEARCH, GENERAL_CHAT, MULTI_AGENT).")
    agents: List[str] = Field(default_factory=list, description="Agents selected for this query.")
    requires_live_data: bool = False
    requires_documents: bool = False
    requires_finance: bool = False
    requires_product: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reasoning_summary: str = Field(default="")


class SupervisorDecision(RoutingDecision):
    """Backwards compatibility alias for SupervisorDecision."""
    requires_rag: bool = False
    requires_web: bool = False
    requires_code: bool = False


class ChatResponse(BaseModel):
    conversation_id: str = Field(..., description="Active conversation identifier.")
    answer: str = Field(..., description="Assistant's final response.")
    agent: str = Field(default="general_agent", description="The primary agent or workflow that answered.")
    sources: List[SourceCitation] = Field(default_factory=list, description="Citations used in the response.")
    confidence: Optional[float] = Field(default=1.0, description="Overall confidence score.")
    latency_seconds: Optional[float] = Field(default=None, description="Execution latency in seconds.")
    # Backward-compatible user-facing security contract fields
    status: str = Field(default="ALLOWED", description="User-facing security status (ALLOWED, MASKED, REDACTED, WARNED).")
    security_notice: bool = Field(default=False, description="Whether a privacy/security notice should be displayed.")
    security_title: Optional[str] = Field(default=None, description="User-facing security notice title.")
    security_message: Optional[str] = Field(default=None, description="User-facing security notice body.")
    security_footer: Optional[str] = Field(default=None, description="Optional compact privacy footer.")
    retry_after: Optional[int] = Field(default=None, description="Retry-after duration in seconds if rate limited.")
    request_processed: bool = Field(default=True, description="Whether the request was processed by the AI pipeline.")


class HealthCheck(BaseModel):
    status: str = "healthy"
    version: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    services: Dict[str, Any] = Field(default_factory=dict)
