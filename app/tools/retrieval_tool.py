from typing import List, Dict, Any
from app.rag.hybrid import hybrid_search
from app.guardrails.rag_guard import rag_guard
from app.guardrails.tool_guard import tool_guard
from app.utils.logging import logger


class RetrievalTool:
    """Document & Knowledge Base Hybrid Retrieval Tool."""

    @staticmethod
    async def retrieve_documents(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve relevant context chunks from indexed documents using Hybrid Search."""
        try:
            tool_guard.validate_tool_call("retrieval_tool", {"query": query, "top_k": top_k})
            results = await hybrid_search.search(query, top_k=top_k)
            guarded = rag_guard.validate_and_sanitize_chunks(results)
            return guarded.safe_chunks
        except Exception as e:
            logger.error(f"Error during document retrieval: {e}")
            return []


retrieval_tool = RetrievalTool()
