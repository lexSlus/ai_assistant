"""Persistent writes are gated inside the real LangChain tool execution path."""

import asyncio
import json
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from test_chat_contract import ReplyModel, model_reply

from goavisa.agent import UserContext, build_agent
from goavisa.memory import MEMORY_TOOLS
from goavisa.settings import get_settings


@pytest.mark.parametrize("operation", ["remember_preference", "forget_preference"])
@pytest.mark.parametrize("approved", [False, True])
def test_memory_mutation_waits_for_scope_review(operation, approved):
    async def run():
        owner, cid, rid = (str(uuid.uuid4()) for _ in range(3))
        store = InMemoryStore()
        namespace = (owner, "preferences")
        store.put(namespace, "style", {"value": "original"})
        args = {"key": "style"}
        if operation == "remember_preference":
            args["value"] = "updated"
        model = ReplyModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": operation, "args": args, "id": "mutation"}],
                ),
                model_reply("Done."),
            ]
        )
        calls = []

        async def evaluate(**kwargs):
            assert store.get(namespace, "style").value == {"value": "original"}
            calls.append(kwargs)
            return {"score": approved, "comment": "Scope assessment."}

        agent = build_agent(
            get_settings(),
            checkpointer=InMemorySaver(),
            store=store,
            tools=MEMORY_TOOLS,
            model=model,
            memory_evaluator=evaluate,
        )
        result = await agent.ainvoke(
            {"request_id": rid, "messages": [HumanMessage(content="Current request", id=rid)]},
            {"configurable": {"thread_id": cid}},
            context=UserContext(owner, cid),
        )
        assert len(calls) == 1
        assert json.loads(calls[0]["inputs"])["current_request"] == "Current request"
        item = store.get(namespace, "style")
        if not approved:
            assert item.value == {"value": "original"}
        elif operation == "remember_preference":
            assert item.value == {"value": "updated"}
        else:
            assert item is None
        receipt = next(
            m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == operation
        )
        assert receipt.artifact["memory_scope_review"]["score"] is approved

    asyncio.run(run())
