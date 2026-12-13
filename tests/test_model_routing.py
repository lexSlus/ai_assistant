"""Framework model routing preserves turn boundaries and persisted evidence."""

import asyncio
import uuid

import pytest
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from test_chat_contract import ReplyModel, model_reply
from test_sources import call

from goavisa.agent import UserContext, build_agent
from goavisa.settings import get_settings


@pytest.mark.parametrize("prefix,uses_document_model", [("", True), ("file:", False)])
def test_routing_uses_only_current_turn_excerpts_and_survives_recreation(
    prefix, uses_document_model
):
    async def run():
        settings = get_settings().model_copy(update={"answer_review_enabled": False})
        thread_id, request_id = str(uuid.uuid4()), str(uuid.uuid4())
        source_id = prefix + str(uuid.uuid4())

        @tool
        async def read_document() -> dict:
            """Return test evidence without calling a paid model."""
            return {"source_id": source_id, "text": "A fixture source."}

        async with AsyncPostgresSaver.from_conn_string(
            settings.database_url.get_secret_value()
        ) as saver:
            saver.serde = JsonPlusSerializer(
                allowed_msgpack_modules=[("goavisa.schemas", "AgentReply")]
            )
            config = {"configurable": {"thread_id": thread_id}}
            context = UserContext(str(settings.local_user_id), thread_id)
            first = ReplyModel(responses=[call("read_document", {})])
            specialist = ReplyModel(
                responses=[model_reply("document answer"), model_reply("unused")]
            )
            agent = build_agent(
                settings,
                checkpointer=saver,
                tools=[read_document],
                model=first,
                document_model=specialist,
            )
            # Native LangGraph interruption: evidence is committed before the selected model runs.
            agent.interrupt_after_nodes = ["tools"]
            try:
                await agent.ainvoke(
                    {
                        "messages": [HumanMessage(content="read", id=request_id)],
                        "request_id": request_id,
                    },
                    config,
                    context=context,
                )
                state = await agent.aget_state(config)
                assert state.values["seen_sources"][source_id] == request_id
                resumed_base = ReplyModel(
                    responses=[model_reply("base answer"), model_reply("chat")]
                )
                resumed = build_agent(
                    settings,
                    checkpointer=saver,
                    tools=[read_document],
                    model=resumed_base,
                    document_model=specialist,
                )
                result = await resumed.ainvoke(None, config, context=context)
                assert result["structured_response"].answer == (
                    "document answer" if uses_document_model else "base answer"
                )
                assert specialist.i == int(uses_document_model)

                next_base = ReplyModel(
                    responses=[model_reply("ordinary chat"), model_reply("unused")]
                )
                next_agent = build_agent(
                    settings,
                    checkpointer=saver,
                    tools=[read_document],
                    model=next_base,
                    document_model=specialist,
                )
                next_id = str(uuid.uuid4())
                result = await next_agent.ainvoke(
                    {
                        "messages": [HumanMessage(content="hello", id=next_id)],
                        "request_id": next_id,
                    },
                    config,
                    context=context,
                )
                assert result["structured_response"].answer == "ordinary chat"
                assert specialist.i == int(uses_document_model)
                assert next_base.i == 1
            finally:
                await saver.adelete_thread(thread_id)

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(run())


def test_long_tool_interaction_escalates_without_document_evidence():
    async def run():
        settings = get_settings().model_copy(update={"answer_review_enabled": False})
        thread_id, request_id = str(uuid.uuid4()), str(uuid.uuid4())

        @tool
        async def recall_preferences() -> dict:
            """Return personal preferences, which are not document sources."""
            return {"preferences": [{"key": "color", "value": "yellow"}]}

        async with AsyncPostgresSaver.from_conn_string(
            settings.database_url.get_secret_value()
        ) as saver:
            saver.serde = JsonPlusSerializer(
                allowed_msgpack_modules=[("goavisa.schemas", "AgentReply")]
            )
            base = ReplyModel(
                responses=[
                    call("recall_preferences", {}),
                    call("recall_preferences", {}),
                    call("recall_preferences", {}),
                    model_reply("should not reach this"),
                ]
            )
            specialist = ReplyModel(responses=[model_reply("Hello"), model_reply("unused")])
            agent = build_agent(
                settings,
                checkpointer=saver,
                tools=[recall_preferences],
                model=base,
                document_model=specialist,
            )
            try:
                result = await agent.ainvoke(
                    {
                        "request_id": request_id,
                        "messages": [HumanMessage(content="Hello", id=request_id)],
                    },
                    {"configurable": {"thread_id": thread_id}},
                    context=UserContext(str(settings.local_user_id), thread_id),
                )
                assert result["structured_response"].answer == "Hello"
                assert base.i == 3
                assert specialist.i == 1
                assert not result.get("seen_sources")
            finally:
                await saver.adelete_thread(thread_id)

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(run())
