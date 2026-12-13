"""Task data shared by framework generation and review; no model or agent loop."""

from typing_extensions import TypedDict


class UserFact(TypedDict):
    fact: str
    message_id: str
    quote: str


class QuotedConstraint(TypedDict):
    message_id: str
    quote: str


def contains_quote(text, quote):
    """Check literal provenance, allowing whitespace differences, not paraphrases."""
    normalized = " ".join(str(quote).split())
    return bool(normalized) and normalized in " ".join(str(text).split())


def conversation_snapshot(dialogue, keep=12):
    summaries = [m for m in dialogue if m.additional_kwargs.get("lc_source") == "summarization"]
    recent = [m for m in dialogue if m.additional_kwargs.get("lc_source") != "summarization"]
    return [
        {
            "id": m.id,
            "role": "summary" if m in summaries else "user" if m.type == "human" else "assistant",
            "content": m.content,
        }
        for m in [*summaries, *recent[-keep:]]
    ]


def validate_task_references(intent, history):
    """Model references may only point to real supplied messages, never source IDs."""
    intent = dict(intent)
    messages = {m["id"]: m for m in history if m["id"] and m["role"] != "summary"}
    issues = []
    reference = intent.get("reference_message_id")
    if reference and reference not in messages:
        issues.append({"field": "reference_message_id", "invalid_id": reference})
        intent["reference_message_id"] = None
    if "user_facts" in intent:
        facts = []
        for fact in intent["user_facts"]:
            message = messages.get(fact["message_id"], {})
            if message.get("role") == "user" and contains_quote(
                message["content"], fact["quote"]
            ):
                facts.append(fact)
            else:
                issues.append({"field": "user_facts", "invalid_fact": fact})
        intent["user_facts"] = facts
    # The opt-in procedural resolver uses literal constraints, not free-form inferred
    # requirements. Keep the legacy string contract unchanged for other profiles.
    constraint_evidence = {}
    for field in ("requirements", "content_requirements"):
        values = intent.get(field, [])
        if not values or not all(isinstance(v, dict) for v in values):
            continue
        valid = []
        for value in values:
            message = messages.get(value.get("message_id"), {})
            accepted = (message.get("role") == "user" or
                        message.get("role") == "assistant"
                        and message.get("id") == intent.get("reference_message_id"))
            if accepted and contains_quote(message.get("content", ""), value.get("quote", "")):
                valid.append(value)
            else:
                issues.append({"field": field, "invalid_constraint": value})
        intent[field] = [value["quote"] for value in valid]
        constraint_evidence[field] = valid
    if constraint_evidence:
        intent["constraint_evidence"] = constraint_evidence
    return intent, issues


def content_task(intent):
    """The content assessor has no responsibility for the later file-delivery stage."""
    if intent.get("output_format") not in {"docx", "xlsx"}:
        return intent
    return {
        "scope": intent.get("scope"),
        "task": intent.get("content_request") or intent.get("task"),
        "content_kind": intent.get("content_kind", "table"),
        "reference_message_id": intent.get("reference_message_id"),
        "requirements": intent.get("content_requirements", []),
        "user_facts": intent.get("user_facts", []),
    }
