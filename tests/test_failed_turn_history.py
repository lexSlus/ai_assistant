"""A failed HTTP turn stays in history without becoming another unanswered live task."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from goavisa.rag_context import dialogue_messages, project_delivered_history
from goavisa.task_context import conversation_snapshot
from goavisa.turns import pending_dialogue


@pytest.mark.parametrize("status", ["failed", "superseded"])
def test_prior_failure_retains_question_and_status_before_the_new_active_request(status):
    rows = [{"request_id": "old", "content": "Old subject", "status": status},
            {"request_id": "now", "content": "A different subject", "status": "running"}]
    messages = pending_dialogue(rows)
    snapshot = conversation_snapshot(dialogue_messages(project_delivered_history(messages, "now")))
    assert [row["role"] for row in snapshot] == ["user", "assistant", "user"]
    assert snapshot[0]["content"] == "Old subject"
    assert "no answer was delivered" in snapshot[1]["content"]
    assert snapshot[-1]["id"] == "now"
    assert [m.id for m in messages] == ["old", "delivery-status:old", "now"]


def test_failure_status_does_not_replace_delivered_answer_or_new_turn_evidence():
    messages = [HumanMessage(id="complete", content="Earlier question"),
                AIMessage(id="delivered", content='{"answer": "Delivered answer"}')]
    messages += pending_dialogue([
        {"request_id": "failed", "content": "Then a failure", "status": "failed"},
        {"request_id": "now", "content": "Continue", "status": "running"},
    ])
    current = AIMessage(id="active-read", content="", tool_calls=[
        {"id": "read", "name": "read_document", "args": {"document_id": "example"}},
    ])
    messages.append(current)
    projected = project_delivered_history(messages, "now", {"complete": "Actually delivered"})
    assert projected[1].content == "Actually delivered"
    assert projected[-1] is current
    assert len([m for m in projected if m.additional_kwargs.get("delivery_status")]) == 1
