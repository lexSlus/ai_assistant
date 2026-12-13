"""The real framework must summarize early corrections instead of trimming them away."""

import asyncio
import uuid

from langchain_core.messages import AIMessage, HumanMessage, get_buffer_string
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import PrivateAttr
from test_chat_contract import ReplyModel, model_reply

from goavisa.agent import UserContext, build_agent
from goavisa.settings import get_settings


class CaptureModel(ReplyModel):
    _inputs: list[str] = PrivateAttr(default_factory=list)

    def _generate(self, messages, *args, **kwargs):
        self._inputs.append(get_buffer_string(messages))
        return super()._generate(messages, *args, **kwargs)


def test_summary_receives_entire_removed_history_and_keeps_recent_turn():
    model = CaptureModel(
        responses=[AIMessage(content="Current choice: telescope."), model_reply("OK")]
    )
    settings = get_settings().model_copy(
        update={"summary_trigger_tokens": 5000, "summary_keep_tokens": 1000}
    )
    messages = [
        HumanMessage(content="Originally I chose an album."),
        AIMessage(content="Understood."),
        HumanMessage(content="Correction: replace the album with a telescope."),
        AIMessage(content="Telescope is the current choice."),
    ]
    for i in range(40):
        messages += [
            HumanMessage(content=f"Note {i}: " + "Walk in the park. " * 100),
            AIMessage(content="OK"),
        ]
    messages.append(HumanMessage(content="Return to my corrected choice."))
    agent = build_agent(settings, checkpointer=InMemorySaver(), model=model)

    async def run():
        return await agent.ainvoke(
            {"messages": messages, "request_id": "summary-test"},
            {"configurable": {"thread_id": str(uuid.uuid4())}},
            context=UserContext(str(uuid.uuid4()), str(uuid.uuid4())),
        )

    result = asyncio.run(run())
    assert "Originally I chose an album." in model._inputs[0]
    assert "Correction: replace the album with a telescope." in model._inputs[0]
    assert "Note 35:" in model._inputs[0]
    assert "Current choice: telescope." in model._inputs[1]
    assert "Return to my corrected choice." in model._inputs[1]
    assert len(result["messages"]) < len(messages)
