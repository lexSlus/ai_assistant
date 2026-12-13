"""Provider completion is a technical outcome, independent of an answer verdict."""

import hashlib
import json

from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_function
from openai import APITimeoutError
from pydantic import BaseModel, ValidationError


class ModelStageError(RuntimeError):
    def __init__(self, role, kind, outcome=None):
        self.role = role
        self.kind = kind
        self.outcome = {**(outcome or {}), "role": role, "kind": kind}
        super().__init__(f"{role}_{kind}")


def provider_outcome(error, role):
    """Keep transport failures distinct from schema failures and semantic rejection."""
    response = getattr(error, "response", None)
    headers = response.headers if response is not None else {}
    return {"role": role, "kind": "provider_timeout" if isinstance(error, APITimeoutError)
            else "provider_error", "error_type": type(error).__name__,
            "http_status": getattr(error, "status_code", None),
            "provider_code": getattr(error, "code", None),
            "provider_type": getattr(error, "type", None),
            "provider_request_id": getattr(error, "request_id", None),
            "retry_after": headers.get("retry-after")}


def final_answer_message(message):
    """Select explicit final-phase blocks without altering persisted raw messages."""
    if not isinstance(message.content, list):
        return message
    final = [block for block in message.content if isinstance(block, dict)
             and block.get("type") == "text" and block.get("phase") == "final_answer"]
    if (len(final) > 1 and all(block.get("id") for block in final)
            and len({block["id"] for block in final}) == len(final)
            and len({block.get("text") for block in final}) == 1):
        final = final[:1]
    return message.model_copy(update={"content": final}) if final else message


def message_outcome(message, role):
    metadata = message.response_metadata or {}
    detail = metadata.get("incomplete_details") or {}
    content = message.content if isinstance(message.content, list) else []
    refusal = bool(message.additional_kwargs.get("refusal")) or any(
        isinstance(block, dict) and block.get("type") == "refusal" for block in content
    )
    status = metadata.get("status")
    finish = metadata.get("finish_reason")
    kind = "completed"
    if detail.get("reason") == "max_output_tokens" or finish == "length":
        kind = "output_limit"
    elif refusal or finish == "content_filter" or detail.get("reason") == "content_filter":
        kind = "refusal"
    elif status is not None and status != "completed":
        kind = "incomplete" if status == "incomplete" else "provider_unfinished"
    return {
        "role": role, "kind": kind, "provider_status": status,
        "incomplete_reason": detail.get("reason"), "finish_reason": finish,
        "response_id": metadata.get("id") or message.id,
        "model": metadata.get("model_name") or metadata.get("model"),
        "usage": message.usage_metadata or {},
    }


def require_completed(message, role):
    outcome = message_outcome(message, role)
    if outcome["kind"] != "completed":
        raise ModelStageError(role, outcome["kind"], outcome)
    return outcome


def parse_stage_message(message, schema, role):
    outcome = require_completed(message, role)
    final = final_answer_message(message)
    text = final.content if isinstance(final.content, str) else "".join(
        block.get("text", "") for block in final.content
        if isinstance(block, dict) and block.get("type") in {"text", "output_text"}
    )
    try:
        # Strict JSON decoding: a partial object is never a completed review.
        value = json.loads(text)
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            value = schema.model_validate(value)
        if not isinstance(value, (dict, BaseModel)):
            raise ValueError("Expected a structured object")
    except (ValueError, ValidationError) as error:
        raise ModelStageError(role, "invalid_schema", {
            **outcome, "error_type": type(error).__name__, "visible_chars": len(text),
        }) from error
    return value


def structured_stage(model, schema, role, *, preserve_refs=False):
    """Use the framework's native JSON schema with decoding AFTER the raw AIMessage.

    Passing a Pydantic class directly to Responses invokes SDK auto-parsing before
    LangChain can emit usage/status callbacks. A plain strict schema keeps that boundary
    observable; Pydantic validation still happens here once completion is established.
    """
    # The framework's raw-schema path preserves shared definitions and applies the
    # same strictness recursively. Pydantic-class conversion expands every $ref.
    specification = (schema.model_json_schema() if preserve_refs and isinstance(schema, type)
                     and issubclass(schema, BaseModel) else schema)
    function = convert_to_openai_function(specification, strict=True)
    llm = model.bind(response_format={"type": "json_schema", "json_schema": {
        "name": function["name"], "schema": function["parameters"], "strict": True,
    }})
    return llm | RunnableLambda(
        lambda message: parse_stage_message(message, schema, role),
        name=f"{role}_structured_result",
    )


def value_hash(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str,
    ).encode()).hexdigest()
