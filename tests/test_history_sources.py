"""A repeated question may reuse evidence, but only after current-corpus revalidation."""

import json
import uuid

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_chat_contract import ReplyModel

from goavisa.agent import UserContext, build_agent
from goavisa.settings import get_settings


@pytest.mark.asyncio
@pytest.mark.parametrize("present_in_current_corpus", [True, False])
async def test_old_reference_is_reread_not_blindly_admitted(present_in_current_corpus):
    source, old_request, request_id, cid = (str(uuid.uuid4()) for _ in range(4))
    reads, evaluations = [], []

    @tool
    async def read_sources(source_ids: list[str]) -> str:
        """Read exact IDs from the server-bound owner/publication."""
        reads.append(source_ids)
        rows = [{"source_id": source, "text": "The verified original clause."}]
        return json.dumps(rows if present_in_current_corpus else [])

    async def evaluate(**kwargs):
        evaluations.append(kwargs)
        assert "The verified original clause." in kwargs["context"]
        return {"score": True, "comment": "Supported."}

    reply = AIMessage(content="", tool_calls=[{
        "name": "AgentReply", "id": "reply",
        "args": {"answer": f"Original clause [{source}]", "source_ids": [source]},
    }])
    agent = build_agent(
        get_settings(), checkpointer=InMemorySaver(),
        model=ReplyModel(responses=[reply, reply]), tools=[read_sources],
        review_evaluator=evaluate,
    )
    result = await agent.ainvoke(
        {
            "request_id": request_id,
            "messages": [HumanMessage(content="Repeat the clause", id=request_id)],
            "seen_sources": {source: old_request},
            "retrieval": {"request_id": request_id, "matches": []},
        },
        {"configurable": {"thread_id": cid}}, context=UserContext("owner", cid, "new-corpus"),
    )
    assert result["answer_review"]["score"] is present_in_current_corpus
    assert (result["seen_sources"][source] == request_id) is present_in_current_corpus
    assert bool(evaluations) is present_in_current_corpus
    assert reads and all(row == [source] for row in reads)
