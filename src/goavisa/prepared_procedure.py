"""One preparation stage in the existing checkpointed LangGraph agent workflow."""

import json

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage
from openai import APIError

from goavisa.form_structure import load_reviewed_forms
from goavisa.model_ledger import current_ledger
from goavisa.model_outcomes import ModelStageError, provider_outcome, value_hash
from goavisa.models import model_for
from goavisa.procedure_evidence import model_bundle, prepare_evidence
from goavisa.procedure_extraction import preparation_parts
from goavisa.procedure_rendering import (
    can_render_procedure,
    render_procedure,
    renderable_request,
)
from goavisa.procedures import (
    CONTRACT_VERSION,
    apply_preparation_patch,
    preparation_repair_payload,
    procedure_extractor,
    procedure_repair,
    validate_requirements,
)
from goavisa.runtime_identity import runtime_identity
from goavisa.schemas import plain_reply


def cache_namespace(owner, publication):
    return (str(owner), "prepared_procedures", str(publication))


class PreparedProcedureMiddleware(AgentMiddleware):
    def __init__(self, settings, reader):
        self.settings, self.reader = settings, reader
        policy = settings.model_copy(update={"reasoning_effort":
            settings.procedure_reasoning_effort or settings.reasoning_effort})
        self.model = model_for(policy, "procedure")
        # Accepted semantic results belong to the exact code and typed execution policy.
        # A deployment invalidates this cache; no manual list of patch-version strings.
        self.profile = value_hash([CONTRACT_VERSION, runtime_identity(policy)])

    async def abefore_model(self, state, runtime):
        try:
            return await self._prepare(state, runtime)
        except ModelStageError as error:
            # Commit the stage outcome at the middleware checkpoint BEFORE stopping
            # the model node. Provider tracing is not the durable source of diagnostics.
            return {"retrieval": {**state.get("retrieval", {}),
                                  "prepared_procedure_required": True,
                                  "procedure": {"version": CONTRACT_VERSION,
                                                "status": "technical_error",
                                                "stage_outcome": error.outcome}}}

    async def awrap_model_call(self, request, handler):
        initial = request.state.get("retrieval", {})
        plan = initial.get("procedure", {})
        if (initial.get("request_id") == request.state.get("request_id")
                and plan.get("status") == "technical_error"):
            outcome = plan["stage_outcome"]
            raise ModelStageError("procedure", outcome["kind"], outcome)
        if (initial.get("request_id") == request.state.get("request_id")
                and plan.get("version") == CONTRACT_VERSION
                and can_render_procedure(plan)
                and renderable_request(initial)):
            ledger = current_ledger.get()
            if ledger:
                await ledger.require_remaining(1, "review")
            admitted = [sid for sid, rid in request.state["seen_sources"].items()
                        if rid == request.state["request_id"]]
            reply = render_procedure(plan, admitted)
            # LangChain's standard short circuit still executes after_agent/source review.
            # This is an application message, not a provider call or invented usage.
            return ModelResponse(result=[AIMessage(content=plain_reply(reply).answer,
                additional_kwargs={"rendered_procedure": reply["rendered_procedure"]})],
                structured_response=reply)
        return await handler(request)

    async def _prepare(self, state, runtime):
        initial = state.get("retrieval", {})
        if (initial.get("request_id") != state.get("request_id")
                or not initial.get("intent", {}).get("needs_full_document")
                or initial.get("intent", {}).get("content_kind") != "instruction"
                or initial.get("intent", {}).get("scope") not in {"document", "mixed"}):
            return None
        primary = sorted(initial.get("research_scope", {}).get("primary_document_ids", []))
        previous = initial.get("procedure", {})
        if previous.get("version") != CONTRACT_VERSION:
            previous = {}  # Re-extract old contracts instead of patching incompatible data.
        if (previous.get("version") == CONTRACT_VERSION
                and previous.get("bundle", {}).get("primary_document_ids") == primary
                and previous.get("status") != "invalidated"):
            return None
        if not primary:
            return {"retrieval": {**initial, "prepared_procedure_required": True}}
        try:
            bundle, sources = await prepare_evidence(self.settings, state, self.reader)
        except ValueError as error:
            raise ModelStageError("procedure", "source_preparation", {
                "reason": str(error),
            }) from error
        forms = await load_reviewed_forms(runtime.store, runtime.context.user_id, bundle)
        if forms:
            bundle = {**bundle, "reviewed_forms": forms,
                      "hash": value_hash([bundle["hash"], {did: form["hash"]
                                                          for did, form in forms.items()}])}
        key = value_hash([self.profile, bundle["hash"]])
        namespace = cache_namespace(runtime.context.user_id, initial["publication_id"])
        store = runtime.store
        cached = await store.aget(namespace, key) if store and not previous else None
        if cached and cached.value.get("accepted") is True:
            plan = validate_requirements(cached.value["plan"], bundle)
            hit = True
        else:
            ledger = current_ledger.get()
            remaining_stages = 1 if renderable_request(initial) else 2
            preparation_calls = (1 if previous.get('status') == 'invalidated'
                                 else len(preparation_parts(bundle)))
            if ledger:
                await ledger.require_remaining(preparation_calls + remaining_stages, "procedure")
            config = {"metadata": {"goavisa_completion_reserve": remaining_stages}}
            try:
                if previous.get("status") == "invalidated":
                    patch = await procedure_repair(self.model, previous, bundle).ainvoke({
                        "evidence": json.dumps(
                            preparation_repair_payload(previous, bundle), ensure_ascii=False,
                        ),
                    }, config=config)
                    plan = apply_preparation_patch(previous, patch, bundle)
                else:
                    extracted = await procedure_extractor(self.model, bundle).ainvoke({
                        "evidence": json.dumps({"originals": model_bundle(bundle),
                                                "preparation_defects": []}, ensure_ascii=False),
                    }, config=config)
                    plan = validate_requirements(extracted, bundle)
            except APIError as error:
                outcome = provider_outcome(error, "procedure")
                raise ModelStageError("procedure", outcome["kind"], {
                    **outcome, "bundle": bundle,
                }) from error
            hit = False
        plan.update(cache_key=key, cache_hit=hit,
                    preparation_parts=preparation_parts(bundle),
                    preparations=previous.get("preparations", 0) + (0 if hit else 1))
        return {"retrieval": {**initial, "matches": sources, "procedure": plan,
                              "prepared_procedure_required": True},
                "seen_sources": {r["source_id"]: state["request_id"] for r in sources}}


async def cache_accepted_plan(runtime, plan):
    if runtime.store and plan.get("status") == "ready" and plan.get("cache_key"):
        await runtime.store.aput(
            cache_namespace(runtime.context.user_id, plan["bundle"]["publication_id"]),
            plan["cache_key"], {"accepted": True, "plan": plan},
        )
