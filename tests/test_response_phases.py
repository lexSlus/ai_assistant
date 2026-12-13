"""Reproduce native multi-phase responses without paying for a model call."""

import json
import uuid

import pytest
from langchain.agents.structured_output import ProviderStrategy, StructuredOutputValidationError
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_chat_contract import ReplyModel

from goavisa.agent import UserContext, build_agent
from goavisa.rag_context import dialogue_messages
from goavisa.schemas import AgentReply
from goavisa.settings import get_settings


@pytest.mark.asyncio
@pytest.mark.parametrize("valid_final", [True, False])
async def test_provider_final_phase_parsed_without_retry_or_losing_history(valid_final):
    rid, cid = str(uuid.uuid4()), str(uuid.uuid4())
    final_text = json.dumps({"answer": "Final", "source_ids": []}) if valid_final else "invalid"
    message = AIMessage(content=[
        {"type": "text", "phase": "commentary", "text": '{"answer":"Working"}'},
        {"type": "text", "phase": "final_answer", "text": final_text},
    ])
    agent = build_agent(
        get_settings(), model=ReplyModel(responses=[message]),
        checkpointer=InMemorySaver(), response_format=ProviderStrategy(AgentReply),
    )
    call = agent.ainvoke(
        {"request_id": rid, "messages": [HumanMessage(id=rid, content="Question")]},
        {"configurable": {"thread_id": cid}}, context=UserContext("owner", cid),
    )
    if not valid_final:
        with pytest.raises(StructuredOutputValidationError):
            await call
        return
    result = await call
    assert result["structured_response"]["answer"] == "Final"
    assert sum(m.type == "ai" for m in result["messages"]) == 1
    assert result["messages"][-1].content == message.content
    assert dialogue_messages(result["messages"])[-1].content == "Final"


@pytest.mark.asyncio
@pytest.mark.parametrize('identical', [True, False])
async def test_repeated_final_messages_are_parsed_once_but_conflicts_are_not_guessed(identical):
    rid, cid = str(uuid.uuid4()), str(uuid.uuid4())
    text = json.dumps({"answer": "Final", "source_ids": []})
    other = text if identical else json.dumps({"answer": "Conflicting", "source_ids": []})
    message = AIMessage(content=[
        {"type": "text", "phase": "final_answer", "id": "msg_one", "text": text},
        {"type": "text", "phase": "final_answer", "id": "msg_two", "text": other},
    ])
    model = ReplyModel(responses=[message, AIMessage(content='Unexpected extra generation')])
    agent = build_agent(
        get_settings(), model=model, checkpointer=InMemorySaver(),
        response_format=ProviderStrategy(AgentReply),
    )
    call = agent.ainvoke(
        {"request_id": rid, "messages": [HumanMessage(id=rid, content="Question")]},
        {"configurable": {"thread_id": cid}}, context=UserContext("owner", cid),
    )
    if not identical:
        with pytest.raises(StructuredOutputValidationError):
            await call
    else:
        result = await call
        assert result["structured_response"]["answer"] == "Final"
        assert result["messages"][-1].content == message.content
        assert dialogue_messages(result["messages"])[-1].content == "Final"
    assert model.i == 1
