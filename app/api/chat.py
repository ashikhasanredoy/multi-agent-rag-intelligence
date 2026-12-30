import uuid
import json
import asyncio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from app.models.schemas import ChatRequest, ChatResponse
from app.graph.workflow import workflow_engine
from app.guardrails.exceptions import GuardrailError
from app.guardrails.input_guard import input_guard
from app.guardrails.streaming_guard import StreamingGuard
from app.guardrails.user_messages import SecurityStatus, build_security_response
from app.utils.logging import logger

router = APIRouter(tags=["Chat"])


def _guardrail_error_response(exc: GuardrailError, conv_id: str) -> JSONResponse:
    headers = {}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(
        status_code=exc.http_status,
        content=exc.to_safe_dict(conversation_id=conv_id),
        headers=headers,
    )


@router.post("/chat")
async def chat_endpoint(request: ChatRequest, http_request: Request):
    """
    Main Chat API Endpoint with Deterministic Input/Output Guardrails and Real-Time Streaming.
    Input validation executes BEFORE LangGraph or any LLM is invoked.
    Streaming output passes through a rolling token-boundary StreamingGuard.
    """
    conv_id = request.conversation_id or f"conv_{uuid.uuid4().hex[:8]}"
    request_id = http_request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:10]}"
    user_role = http_request.headers.get("X-User-Role", "user")
    user_id = http_request.headers.get("X-User-Id")
    confirmed = http_request.headers.get("X-Guardrails-Confirmed", "").lower() == "true"
    client_id = user_id or (http_request.client.host if http_request.client else conv_id)

    # 1. Deterministic Input Guardrails (before LangGraph / LLM)
    try:
        guard_result = input_guard.evaluate(
            request.message,
            conversation_id=conv_id,
            request_id=request_id,
            client_id=client_id,
            history=request.history,
            user_role=user_role,
            confirmed=confirmed,
        )
        safe_message = guard_result.sanitized_text
    except GuardrailError as exc:
        return _guardrail_error_response(exc, conv_id)

    if request.stream:
        async def sse_generator():
            stream_guard = StreamingGuard(
                conversation_id=conv_id,
                request_id=request_id,
                user_role=user_role,
            )
            try:
                # 1. Run multi-agent pipeline with sanitized message
                yield f"data: {json.dumps({'type': 'status', 'content': 'Analyzing & retrieving evidence...'})}\n\n"

                response = await workflow_engine.run(
                    conversation_id=conv_id,
                    query=safe_message,
                    history=request.history,
                    user_id=user_id,
                    user_role=user_role,
                    request_id=request_id,
                    input_guard_result=guard_result,
                )

                # 2. Emit active agent, verified sources, and real security notice metadata
                sources_data = [s.model_dump() for s in response.sources] if response.sources else []
                meta_event = {
                    "type": "metadata",
                    "agent": response.agent,
                    "sources": sources_data,
                    "latency": response.latency_seconds,
                    "status": response.status,
                    "security_notice": response.security_notice,
                    "security_title": response.security_title,
                    "security_message": response.security_message,
                    "security_footer": response.security_footer,
                    "request_processed": response.request_processed,
                    "conversation_id": conv_id,
                }
                yield f"data: {json.dumps(meta_event)}\n\n"

                # 3. Stream text content tokens through StreamingGuard (rolling validation buffer)
                full_text = response.answer or ""
                words = full_text.split(" ")
                for i, word in enumerate(words):
                    token = word + (" " if i < len(words) - 1 else "")
                    decision = stream_guard.push_token(token)
                    if decision.cancelled:
                        interrupted = build_security_response(
                            category="streaming_policy_violation",
                            status=SecurityStatus.INTERRUPTED,
                            conversation_id=conv_id,
                        )
                        yield f"data: {json.dumps({'type': 'security_interrupted', **interrupted.model_dump()})}\n\n"
                        return
                    if decision.safe_to_emit:
                        yield f"data: {json.dumps({'type': 'token', 'content': decision.safe_to_emit})}\n\n"
                        await asyncio.sleep(0.015)

                final_decision = stream_guard.finalize()
                if final_decision.cancelled:
                    interrupted = build_security_response(
                        category="streaming_policy_violation",
                        status=SecurityStatus.INTERRUPTED,
                        conversation_id=conv_id,
                    )
                    yield f"data: {json.dumps({'type': 'security_interrupted', **interrupted.model_dump()})}\n\n"
                    return
                if final_decision.safe_to_emit:
                    yield f"data: {json.dumps({'type': 'token', 'content': final_decision.safe_to_emit})}\n\n"

                yield f"data: {json.dumps({'type': 'done'})}\n\n"
            except GuardrailError as exc:
                safe_payload = exc.to_safe_dict(conversation_id=conv_id)
                yield f"data: {json.dumps({'type': 'security_blocked', **safe_payload})}\n\n"
            except Exception as e:
                logger.error(f"Streaming error in /chat: {str(e)}")
                err_payload = build_security_response(
                    category="internal_error",
                    status=SecurityStatus.INTERNAL_ERROR,
                    conversation_id=conv_id,
                )
                yield f"data: {json.dumps({'type': 'security_blocked', **err_payload.model_dump()})}\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    try:
        # Non-streaming execution (output guardrails run inside workflow_engine)
        response = await workflow_engine.run(
            conversation_id=conv_id,
            query=safe_message,
            history=request.history,
            user_id=user_id,
            user_role=user_role,
            request_id=request_id,
            input_guard_result=guard_result,
        )
        return response
    except GuardrailError as exc:
        return _guardrail_error_response(exc, conv_id)
    except Exception as e:
        logger.error(f"Chat workflow execution failed: {str(e)}")
        err_payload = build_security_response(
            category="internal_error",
            status=SecurityStatus.INTERNAL_ERROR,
            conversation_id=conv_id,
        )
        return JSONResponse(status_code=500, content=err_payload.model_dump())
