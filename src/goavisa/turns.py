"""HTTP idempotency and visible transcript, using SQL transactions and graph checkpoints.

The framework executes the agent. This adapter only coordinates the durable API result.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid

from fastapi import HTTPException
from langchain.agents.structured_output import StructuredOutputValidationError
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from openai import APIError, APITimeoutError
from psycopg.types.json import Jsonb

from goavisa.agent import UserContext
from goavisa.answer_review import AnswerReviewError, require_current_review
from goavisa.artifacts import ArtifactDeliveryError
from goavisa.citations import CitationError
from goavisa.evidence import SourceToolResultError
from goavisa.model_outcomes import ModelStageError
from goavisa.observability import observe_turn
from goavisa.rag_context import RetrievalUnavailable
from goavisa.schemas import ChatRequest, ChatResponse, plain_reply
from goavisa.streaming import invoke_agent


class ModelOutputLimitExceededError(RuntimeError):
    """The provider ended a generation before returning its structured answer."""


def output_limit_exceeded(message) -> bool:
    metadata = message.response_metadata if message is not None else {}
    return (
        (metadata.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
        or metadata.get("finish_reason") == "length"
    )


def pending_dialogue(rows):
    """Retain failed user questions as history, not as an unclosed queue of new requests."""
    messages = []
    for row in rows:
        rid = str(row["request_id"])
        messages.append(HumanMessage(content=row["content"], id=rid))
        if row["status"] in {"failed", "superseded"}:
            messages.append(AIMessage(
                id=f"delivery-status:{rid}",
                content="The previous request did not complete; no answer was delivered.",
                additional_kwargs={"delivery_status": row["status"]},
            ))
    return messages


def provider_reason(error: Exception) -> str:
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if status in (401, 403):
        return "provider_authentication_failed"
    if status == 429:
        return (
            "provider_quota_exhausted"
            if code in {"insufficient_quota", "credit_balance_exhausted"}
            else "provider_rate_limited"
        )
    if isinstance(error, (TimeoutError, APITimeoutError)):
        return "provider_timeout"
    return "provider_unavailable"


async def execute_turn(app, request: ChatRequest, progress=None) -> ChatResponse:
    settings = app.state.settings
    owner = settings.local_user_id
    if request.user_id is not None:
        raise HTTPException(400, "client_identity_not_accepted")
    digest = hashlib.sha256(
        json.dumps(request.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()
    conversation_id = request.conversation_id or uuid.uuid5(owner, str(request.request_id))
    async with app.state.pool.connection() as conn:
        existing = await (
            await conn.execute(
                "SELECT * FROM app_requests WHERE user_id=%s AND request_id=%s",
                (owner, request.request_id),
            )
        ).fetchone()
        if existing:
            if existing["payload_hash"] != digest:
                raise HTTPException(409, "request_payload_mismatch")
            conversation_id = existing["conversation_id"]
            if existing["status"] == "complete":
                return ChatResponse.model_validate(existing["response"])
            if existing["status"] == "failed":
                raise HTTPException(410, existing["error_reason"] or "request_failed")
        locked = await (
            await conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired",
                (str(conversation_id),),
            )
        ).fetchone()
        if not locked["acquired"]:
            raise HTTPException(409, "request_already_processing")
        try:
            with observe_turn(app, request, conversation_id) as span:
                response = await _locked_turn(app, conn, request, conversation_id, digest, progress)
                if span:
                    from goavisa.model_ledger import current_ledger

                    span.update(output={**response.model_dump(mode="json"),
                                        "model_call_ledger": current_ledger.get().snapshot()})
                return response
        finally:
            await conn.execute(
                "SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (str(conversation_id),)
            )


async def _locked_turn(app, conn, request, conversation_id, digest, progress=None):
    settings = app.state.settings
    owner = settings.local_user_id
    async with conn.transaction():
        conversation = await (
            await conn.execute(
                "SELECT * FROM app_conversations WHERE id=%s FOR UPDATE", (conversation_id,)
            )
        ).fetchone()
        if conversation is None:
            if request.conversation_id:
                raise HTTPException(409, "conversation_not_available")
            conversation = await (
                await conn.execute(
                    "INSERT INTO app_conversations(id,user_id,title) VALUES(%s,%s,%s) RETURNING *",
                    (conversation_id, owner, request.query[:80]),
                )
            ).fetchone()
        if conversation["user_id"] != owner:
            raise HTTPException(409, "conversation_not_available")
        if conversation["engine_version"] == "legacy-readonly":
            raise HTTPException(409, "Це архівна розмова. Для продовження створіть новий чат.")
        record = await (
            await conn.execute(
                "SELECT * FROM app_requests WHERE user_id=%s AND request_id=%s",
                (owner, request.request_id),
            )
        ).fetchone()
        if record:
            if record["payload_hash"] != digest:
                raise HTTPException(409, "request_payload_mismatch")
            if record["status"] == "complete":
                return ChatResponse.model_validate(record["response"])
            if record["status"] == "failed":
                raise HTTPException(410, record["error_reason"] or "request_failed")
        if not record:
            if request.client_turn_sequence <= conversation["last_sequence"]:
                raise HTTPException(410, "request_superseded")
            await conn.execute(
                "UPDATE app_requests SET status='failed',error_reason='request_superseded' "
                "WHERE conversation_id=%s AND status='running'",
                (conversation_id,),
            )
            publication = await (
                await conn.execute(
                    "SELECT id FROM corpus_publications WHERE user_id=%s AND active",
                    (owner,),
                )
            ).fetchone()
            await conn.execute(
                "INSERT INTO app_requests(user_id,request_id,conversation_id,payload_hash,sequence,"
                "status,publication_id) VALUES(%s,%s,%s,%s,%s,'running',%s)",
                (
                    owner,
                    request.request_id,
                    conversation_id,
                    digest,
                    request.client_turn_sequence,
                    publication["id"] if publication else None,
                ),
            )
            await conn.execute(
                "UPDATE app_conversations SET last_sequence=%s WHERE id=%s",
                (request.client_turn_sequence, conversation_id),
            )
        # Accept the user's message durably before tools or the provider can fail.
        # Only a completed, verified assistant reply is published below.
        await conn.execute(
            "INSERT INTO app_messages(id,conversation_id,request_id,sequence,role,content) "
            "VALUES(%s,%s,%s,%s,'user',%s) "
            "ON CONFLICT(conversation_id,request_id,role) DO NOTHING",
            (
                uuid.uuid4(),
                conversation_id,
                request.request_id,
                request.client_turn_sequence,
                request.query,
            ),
        )
        await conn.execute(
            "UPDATE app_conversations SET updated_at=now() WHERE id=%s", (conversation_id,)
        )
    # Keep the framework graph-step default. Model/tool limits and the request deadline
    # bound actual work; counting middleware nodes as 60 steps could abort before synthesis.
    from goavisa.model_ledger import current_ledger

    ledger = current_ledger.get()
    if ledger:
        await ledger.restore()
    config = {"configurable": {"thread_id": str(conversation_id)},
              "callbacks": [ledger] if ledger else []}
    if progress:
        await progress("Опрацьовую запит…", str(conversation_id))
    if settings.langfuse_enabled:
        from langfuse.langchain import CallbackHandler

        config["callbacks"].append(CallbackHandler(public_key=settings.langfuse_public_key))
        config["metadata"] = {
            "langfuse_user_id": str(owner),
            "langfuse_session_id": str(conversation_id),
            "request_id": str(request.request_id),
            **getattr(app.state, "runtime_identity", {}),
        }
    try:
        publication = await (
            await conn.execute(
                "SELECT p.* FROM corpus_publications p "
                "JOIN app_requests a ON a.publication_id=p.id "
                "WHERE a.user_id=%s AND a.request_id=%s",
                (owner, request.request_id),
            )
        ).fetchone()
        async with asyncio.timeout(settings.request_timeout):
            agent = await app.state.agent_for(publication)
            delivered = await (
                await conn.execute(
                    "SELECT request_id,response->>'answer' AS answer FROM app_requests "
                    "WHERE user_id=%s AND conversation_id=%s AND status='complete' "
                    "ORDER BY sequence DESC LIMIT 12",
                    (owner, conversation_id),
                )
            ).fetchall()
            context = UserContext(
                str(owner), str(conversation_id), str(publication["id"]) if publication else None,
                {str(row["request_id"]): row["answer"] for row in delivered if row["answer"]},
            )
            snapshot = await agent.aget_state(config) if record else None
            if snapshot and snapshot.values.get("request_id") == str(request.request_id):
                if snapshot.next:
                    result = await invoke_agent(agent, None, config, context, progress)
                else:
                    result = snapshot.values
            else:
                if conversation["checkpoint_id"]:
                    config["configurable"]["checkpoint_id"] = conversation["checkpoint_id"]
                    messages = []
                else:
                    messages = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
                # Branch from the last committed answer, retaining accepted user questions
                # from failed/superseded turns without inheriting unfinished model/tool drafts.
                pending = await (
                    await conn.execute(
                        "SELECT m.request_id,m.content,r.status FROM app_messages m "
                        "JOIN app_requests r ON r.conversation_id=m.conversation_id "
                        "AND r.request_id=m.request_id "
                        "WHERE m.conversation_id=%s AND m.role='user' "
                        "AND m.sequence > COALESCE((SELECT max(sequence) FROM app_requests "
                        "WHERE conversation_id=%s AND status='complete'),0) "
                        "AND m.sequence <= %s ORDER BY m.sequence",
                        (conversation_id, conversation_id, request.client_turn_sequence),
                    )
                ).fetchall()
                messages.extend(pending_dialogue(pending))
                result = await invoke_agent(
                    agent,
                    {"messages": messages, "request_id": str(request.request_id),
                     "structured_response": None, "answer_review": {}, "compound_procedure": {},
                     "research": {}},
                    config,
                    context,
                    progress,
                )
            last_model = next((m for m in reversed(result["messages"]) if m.type == "ai"), None)
            if output_limit_exceeded(last_model):
                raise ModelOutputLimitExceededError("model_output_token_limit")
            reply = plain_reply(result["structured_response"])
            from goavisa.research_state import require_primary_readiness

            require_primary_readiness(result, reply)
            require_current_review(result, settings.answer_review_enabled)
            if app.state.present_reply:
                response = await app.state.present_reply(reply, result, request, conversation_id)
            else:
                if reply.source_ids:
                    raise ValueError("unknown_source_reference")
                response = ChatResponse(
                    answer=reply.answer,
                    conversation_id=str(conversation_id),
                    request_id=str(request.request_id),
                    client_turn_sequence=request.client_turn_sequence,
                    status=reply.status,
                    document_choices=reply.document_choices,
                )
            latest = await agent.aget_state({"configurable": {"thread_id": str(conversation_id)}})
            checkpoint_id = latest.config["configurable"]["checkpoint_id"]
            artifact = None
            output_format = result.get("retrieval", {}).get("intent", {}).get("output_format")
            if output_format in {"docx", "xlsx"} and reply.status != "clarification":
                from goavisa.artifacts import prepare_artifact

                if progress:
                    await progress("Створюю файл…")
                try:
                    artifact = await prepare_artifact(settings, response, output_format)
                except Exception as error:
                    raise ArtifactDeliveryError("artifact_creation_failed") from error
                response.answer += f"\n\n[Завантажити {output_format.upper()}]({artifact['url']})"
    except Exception as error:
        is_provider_error = isinstance(error, APIError)
        reason = provider_reason(error) if is_provider_error else "assistant_internal_error"
        http_status = 503 if is_provider_error else 500
        if type(error).__name__ == "ModelCallLimitExceededError":
            reason, http_status = "model_call_limit_exhausted", 503
        if type(error).__name__ == "ToolCallLimitExceededError":
            reason, http_status = "tool_call_limit_exhausted", 503
        if isinstance(error, TimeoutError):
            reason, http_status = "request_budget_exhausted", 504
        if isinstance(error, CitationError):
            reason, http_status = "citation_verification_failed", 502
        if isinstance(error, (AnswerReviewError, StructuredOutputValidationError)):
            reason, http_status = "answer_verification_failed", 502
        if isinstance(error, ModelStageError):
            if error.kind == "output_limit":
                reason = ("review_output_limit_exhausted" if error.role == "review"
                          else "model_output_limit_exhausted")
            else:
                reason = ("review_unavailable" if error.role == "review"
                          else "model_response_unavailable")
            http_status = 502
            if error.kind in {"provider_timeout", "provider_error"}:
                reason, http_status = error.kind, 503
        # ProviderStrategy can reject an empty/truncated response before the graph
        # publishes an AI message. Inspect the framework exception's original message.
        if isinstance(error, ModelOutputLimitExceededError) or (
            isinstance(error, StructuredOutputValidationError)
            and output_limit_exceeded(error.ai_message)
        ):
            reason, http_status = "model_output_limit_exhausted", 502
        if isinstance(error, (RetrievalUnavailable, SourceToolResultError)):
            reason, http_status = "retrieval_unavailable", 503
        if isinstance(error, ArtifactDeliveryError):
            reason, http_status = "artifact_delivery_failed", 502
        await conn.execute(
            "UPDATE app_requests SET status='failed',error_reason=%s,completed_at=now() "
            "WHERE user_id=%s AND request_id=%s",
            (reason, owner, request.request_id),
        )
        # Logs carry exception class, never provider request bodies or secrets.
        app.state.logger.warning(
            "turn_failed type=%s request_id=%s", type(error).__name__, request.request_id
        )
        raise HTTPException(http_status, reason) from None
    async with conn.transaction():
        if artifact:
            await conn.execute(
                "INSERT INTO app_artifacts(id,user_id,request_id,filename,media_type,sha256,"
                "object_key,object_version) VALUES(%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(id) DO NOTHING",
                (
                    artifact["id"],
                    owner,
                    request.request_id,
                    artifact["filename"],
                    artifact["media_type"],
                    artifact["sha256"],
                    artifact["object_key"],
                    artifact["object_version"],
                ),
            )
        for role, text in (("user", request.query), ("assistant", response.answer)):
            await conn.execute(
                "INSERT INTO app_messages(id,conversation_id,request_id,sequence,role,content,"
                "sources,citations,document_choices) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(conversation_id,request_id,role) DO NOTHING",
                (
                    uuid.uuid4(),
                    conversation_id,
                    request.request_id,
                    request.client_turn_sequence,
                    role,
                    text,
                    Jsonb(response.sources if role == "assistant" else []),
                    Jsonb(
                        [c.model_dump() for c in response.citations] if role == "assistant" else []
                    ),
                    Jsonb(
                        [c.model_dump() for c in response.document_choices]
                        if role == "assistant"
                        else []
                    ),
                ),
            )
        await conn.execute(
            "UPDATE app_requests SET status='complete',response=%s,completed_at=now() "
            "WHERE user_id=%s AND request_id=%s",
            (Jsonb(response.model_dump(mode="json")), owner, request.request_id),
        )
        await conn.execute(
            "UPDATE app_conversations SET checkpoint_id=%s,updated_at=now() WHERE id=%s",
            (checkpoint_id, conversation_id),
        )
    return response
