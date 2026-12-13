"""Standard Langfuse request span and attribute propagation for all framework calls."""

from collections import Counter
from contextlib import contextmanager

from goavisa.model_ledger import ModelCallLedger, current_ledger


@contextmanager
def observe_turn(app, request, conversation_id):
    ledger = ModelCallLedger(
        app.state.settings.max_total_model_calls, store=getattr(app.state, "store", None),
        owner_id=app.state.settings.local_user_id, request_id=request.request_id,
    )
    token = current_ledger.set(ledger)
    try:
        with _observe_turn(app, request, conversation_id) as span:
            try:
                yield span
            except BaseException:
                if span:
                    span.update(output={"model_call_ledger": ledger.snapshot()})
                raise
            finally:
                if span:
                    span.update(metadata={"model_call_count": len(ledger.calls),
                                          "model_role_counts": dict(Counter(
                                              c["role"] for c in ledger.calls.values()))})
    finally:
        current_ledger.reset(token)


@contextmanager
def _observe_turn(app, request, conversation_id):
    if not app.state.settings.langfuse_enabled:
        yield None
        return
    from langfuse import Langfuse, propagate_attributes

    with (
        propagate_attributes(
            user_id=str(app.state.settings.local_user_id),
            session_id=str(conversation_id),
            trace_name="chat-turn",
            metadata={"request_id": str(request.request_id),
                      **getattr(app.state, "runtime_identity", {})},
        ),
        app.state.langfuse.start_as_current_observation(
            as_type="span",
            name="chat-turn",
            trace_context={"trace_id": Langfuse.create_trace_id(seed=str(request.request_id))},
            input={"query": request.query},
        ) as span,
    ):
        yield span
