"""Native structured responses keep review routing and public dialogue consistent."""

import json
import uuid

import pytest
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_summarization import CaptureModel

from goavisa.agent import UserContext, build_agent
from goavisa.rag_context import DocumentContextMiddleware, dialogue_messages
from goavisa.schemas import AgentReply
from goavisa.settings import get_settings


@pytest.mark.asyncio
async def test_native_review_repairs_without_fake_tool_receipt_and_hides_rejected_draft():
    source, publication, cid, rid = (str(uuid.uuid4()) for _ in range(4))
    replies = [
        {"answer": "Unsupported draft", "source_ids": []},
        {"answer": f"Supported answer [{source}]", "source_ids": [source]},
    ]
    model = CaptureModel(responses=[AIMessage(content=json.dumps(r)) for r in replies])
    reviews = []

    async def lookup(query):
        return [{"source_id": source, "text": "Supported answer"}]

    async def evaluate(**kwargs):
        reviews.append(kwargs)
        return {"score": len(reviews) == 2, "comment": "Remove the unsupported draft."}

    agent = build_agent(
        get_settings(), checkpointer=InMemorySaver(), model=model,
        response_format=ProviderStrategy(AgentReply), review_evaluator=evaluate,
        retrieval_middleware=DocumentContextMiddleware(
            FakeListChatModel(responses=["query"]), lookup, publication
        ),
    )
    result = await agent.ainvoke(
        {"request_id": rid, "messages": [HumanMessage(content="Question", id=rid)]},
        {"configurable": {"thread_id": cid}}, context=UserContext("test", cid, publication),
    )
    assert result["answer_review"]["score"] is True
    assert result["answer_review"]["attempts"] == 2
    assert "Remove the unsupported draft." in model._inputs[1]
    assert not any(m.type == "tool" for m in result["messages"])
    visible = dialogue_messages(result["messages"])
    assert [m.content for m in visible] == ["Question", f"Supported answer [{source}]"]
