from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from goavisa.agent import build_agent
from goavisa.artifacts import router as artifact_router
from goavisa.citations import present_reply
from goavisa.document_api import router as document_router
from goavisa.document_tools import toolbox_client, tools_for
from goavisa.memory import MEMORY_TOOLS
from goavisa.models import model_for
from goavisa.rag_context import document_context
from goavisa.runtime_identity import runtime_identity
from goavisa.schemas import ChatRequest, ChatResponse
from goavisa.settings import Settings, get_settings
from goavisa.streaming import chat_event_response
from goavisa.turns import execute_turn


def create_app(settings: Settings | None = None, *, model=None) -> FastAPI:
    settings = settings or get_settings()
    identity = runtime_identity(settings)

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncConnectionPool(
            settings.database_url.get_secret_value(),
            min_size=2,
            max_size=12,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        ) as pool:
            await pool.wait()
            saver = AsyncPostgresSaver(
                pool,
                serde=JsonPlusSerializer(
                    allowed_msgpack_modules=[
                        ("goavisa.schemas", name)
                        for name in ("AgentReply", "StructuredReply", "AnswerBlock")
                    ]
                ),
            )
            await saver.setup()
            store = AsyncPostgresStore(pool)
            await store.setup()
            app.state.pool = pool
            app.state.saver = saver
            app.state.store = store
            app.state.agent = build_agent(
                settings, checkpointer=saver, store=store, tools=MEMORY_TOOLS, model=model
            )
            client = toolbox_client(settings)
            agents = {}

            async def agent_for(publication):
                key = str(publication["id"]) if publication else "none"
                if key not in agents:
                    tools = await tools_for(settings, client, publication)
                    agents[key] = build_agent(
                        settings,
                        checkpointer=saver,
                        store=store,
                        tools=[*MEMORY_TOOLS, *tools],
                        model=model,
                        retrieval_middleware=(
                            document_context(
                                settings, publication, model_for(settings, "query"), tools
                            )
                            if model is None
                            else None  # Technical tests inject models; live API always retrieves.
                        ),
                    )
                    if len(agents) > 8:
                        agents.pop(next(iter(agents)))
                return agents[key]

            app.state.agent_for = agent_for
            app.state.langfuse = None
            if settings.langfuse_enabled:
                from langfuse import Langfuse

                app.state.langfuse = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key.get_secret_value(),
                    base_url=settings.langfuse_url,
                    environment="local",
                    release=identity["build_id"],
                )
            app.state.ready = True
            try:
                yield
            finally:
                app.state.ready = False
                # Finish already accepted streamed turns before closing their DB/tool clients.
                if app.state.active_turns:
                    await asyncio.gather(*app.state.active_turns, return_exceptions=True)
                if app.state.langfuse:
                    await asyncio.to_thread(app.state.langfuse.flush)
                await asyncio.to_thread(client.close)

    app = FastAPI(title="GoAvisa Assistant", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.runtime_identity = identity
    app.state.ready = False
    app.state.active_turns = set()

    async def render(reply, result, request, conversation_id):
        return await present_reply(app, reply, result, request, conversation_id)

    app.state.present_reply = render
    app.state.logger = logging.getLogger("goavisa")
    app.include_router(document_router)
    app.include_router(artifact_router)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
        ],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    async def health():
        if not app.state.ready or (
            settings.model_provider == "openai"
            and not settings.openai_api_key.get_secret_value()
            and model is None
        ):
            raise HTTPException(503, "not_ready")
        async with app.state.pool.connection() as conn:
            await conn.execute("SELECT 1 FROM app_conversations LIMIT 1")
        return {"status": "ok", "ready": True, "engine": "langchain", "version": "0.1.0",
                **identity}

    @app.post("/api/v1/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest, http_request: Request):
        if "text/event-stream" in http_request.headers.get("accept", ""):
            return chat_event_response(app, request)
        return await execute_turn(app, request)

    @app.get("/api/v1/chat/conversations")
    @app.get("/api/v1/admin/conversations")
    async def conversations():
        async with app.state.pool.connection() as conn:
            return await (
                await conn.execute(
                    "SELECT id,user_id,title,engine_version,created_at,updated_at "
                    "FROM app_conversations "
                    "WHERE user_id=%s ORDER BY updated_at DESC",
                    (settings.local_user_id,),
                )
            ).fetchall()

    @app.get("/api/v1/chat/conversations/{conversation_id}/messages")
    @app.get("/api/v1/admin/conversations/{conversation_id}/messages")
    async def messages(conversation_id: uuid.UUID):
        async with app.state.pool.connection() as conn:
            conversation = await (
                await conn.execute(
                    "SELECT id FROM app_conversations WHERE id=%s AND user_id=%s",
                    (conversation_id, settings.local_user_id),
                )
            ).fetchone()
            if not conversation:
                raise HTTPException(404, "conversation_not_found")
            return await (
                await conn.execute(
                    "SELECT id,request_id AS turn_id,sequence,role,content,sources,citations,"
                    "document_choices,created_at FROM app_messages WHERE conversation_id=%s "
                    "ORDER BY sequence, CASE WHEN role='user' THEN 0 ELSE 1 END",
                    (conversation_id,),
                )
            ).fetchall()

    @app.delete("/api/v1/admin/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: uuid.UUID):
        async with app.state.pool.connection() as conn:
            locked = await (
                await conn.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended(%s,0)) AS acquired",
                    (str(conversation_id),),
                )
            ).fetchone()
            if not locked["acquired"]:
                raise HTTPException(409, "request_already_processing")
            try:
                async with conn.transaction():
                    row = await (
                        await conn.execute(
                            "DELETE FROM app_conversations WHERE id=%s AND user_id=%s RETURNING id",
                            (conversation_id, settings.local_user_id),
                        )
                    ).fetchone()
                    if not row:
                        raise HTTPException(404, "conversation_not_found")
                    await app.state.saver.adelete_thread(str(conversation_id))
            finally:
                await conn.execute(
                    "SELECT pg_advisory_unlock(hashtextextended(%s,0))", (str(conversation_id),)
                )
        return {"deleted": True}

    return app
