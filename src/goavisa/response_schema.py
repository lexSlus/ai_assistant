"""Typed domain responses, parsed and validated by the framework provider strategy."""

from typing import Literal

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelResponse
from langchain.agents.structured_output import (
    ProviderStrategy,
    ProviderStrategyBinding,
    StructuredOutputValidationError,
)
from langchain_core.language_models import BaseChatModel
from pydantic import ConfigDict, Field, create_model

from goavisa.answer_revisions import AnswerRevisions, SourceLineReference, SpanRevision
from goavisa.model_outcomes import (
    ModelStageError,
    final_answer_message,
    require_completed,
    structured_stage,
)
from goavisa.procedure_fields import assemble_requirement_blocks, render_form_fields
from goavisa.procedures import CONTRACT_VERSION
from goavisa.schemas import AgentReply, AnswerBlock, DocumentChoice, StructuredReply


def native_reply_type(reply_type, known_sources, *, plan=None, partial=False):
    """Use public Pydantic models; no JSON-schema surgery or private strategy overrides."""
    known = tuple(sorted(set(known_sources)))
    source_ids = (list[Literal[known]] if 0 < len(known) <= 250
                  else AnswerBlock.model_fields["source_ids"].annotation)
    source_field = Field(max_length=0 if not known else None,
                         description=AnswerBlock.model_fields["source_ids"].description)
    config = ConfigDict(extra="forbid")
    if issubclass(reply_type, AnswerRevisions):
        reference = create_model("BoundSourceLine", __base__=SourceLineReference,
                                 __config__=config)
        change = create_model("BoundSpanRevision", __base__=SpanRevision, __config__=config,
                              source_ids=(source_ids, source_field),
                              quote=(reference | None, ...), support=(list[reference], ...))
        return create_model("BoundAnswerRevisions", __base__=AnswerRevisions, __config__=config,
                            changes=(list[change], Field(min_length=1)))
    choice = create_model("BoundDocumentChoice", __base__=DocumentChoice, __config__=config)
    status = Literal["partial", "clarification"] if partial else StructuredReply.model_fields[
        "status"].annotation
    common = {"follow_up": (str | None, Field(description=
                    StructuredReply.model_fields["follow_up"].description)),
              "document_choices": (list[choice], ...), "status": (status, ...)}
    if issubclass(reply_type, StructuredReply):
        block = create_model("BoundAnswerBlock", __base__=AnswerBlock, __config__=config,
                             source_ids=(source_ids, source_field),
                             text=(str, Field(min_length=1, description=
                                              AnswerBlock.model_fields["text"].description)))
        if plan and plan.get("requirements"):
            ordered_block = create_model("ProcedureStep", __base__=block, __config__=config,
                                         order=(int, Field(ge=0, description=
                                             "Logical step order in the explanation, independent "
                                             "of document layout. Same-stage branches may tie.")))
            sections = create_model("RequirementBlocks", __config__=config,
                                    __doc__="One action/actor/condition paragraph per duty. "
                                            "The server adds bound form fields and roles; do not "
                                            "duplicate those field lists in the paragraph.", **{
                r["id"]: (ordered_block, ...) for r in plan["requirements"]
            })
            return create_model("PreparedReply", __config__=config, **common,
                                requirement_blocks=(sections, ...))
        return create_model("BoundStructuredReply", __base__=reply_type, __config__=config,
                            **common, blocks=(list[block], Field(min_length=1)))
    return create_model("BoundAgentReply", __base__=reply_type, __config__=config, **common,
                        source_ids=(source_ids, source_field))


def strict_reply_schema(known_sources=(), reply_type=AgentReply):
    """Compatibility export for inspection tools; runtime uses the typed model directly."""
    return native_reply_type(reply_type, known_sources).model_json_schema()


class NativeCitationSchemaMiddleware(AgentMiddleware):
    async def awrap_model_call(self, request, handler):
        coverage_required = False
        review = request.state.get("answer_review", {})
        role = ("repair" if review.get("request_id") == request.state.get("request_id")
                and review.get("score") is False else "agent")
        if isinstance(request.response_format, ProviderStrategy):
            reply_type = request.response_format.schema
            research = request.state.get("research", {})
            initial = request.state.get("retrieval", {})
            plan = initial.get("procedure", {})
            if (plan.get("version") == CONTRACT_VERSION
                    and plan.get("status") in {"ready", "incomplete"} and plan.get("requirements")
                    and isinstance(reply_type, type) and issubclass(reply_type, StructuredReply)):
                coverage_required = True
            partial = ((initial.get("prepared_procedure_required")
                        and plan.get("status") != "ready") or (
                            research.get("request_id") == request.state.get("request_id")
                            and research.get("primary_readiness") not in {
                                "complete", "not_required"}))
            schema = (reply_type if isinstance(reply_type, dict) else native_reply_type(
                reply_type, request.state.get("seen_sources", {}),
                plan=plan if coverage_required else None, partial=partial,
            ))
            request = request.override(
                response_format=ProviderStrategy(
                    schema,
                    strict=True,
                )
            )
        try:
            result = await handler(request)
            for message in result.result:
                if message.type == "ai":
                    require_completed(message, role)
            if coverage_required:
                result = self.finalize_fields(result, request.state, role)
            if hasattr(result.structured_response, "model_dump"):
                # Request-specific model classes validate at the provider boundary.
                # Checkpoints contain plain data, never dynamically registered classes.
                result.structured_response = result.structured_response.model_dump(mode="json")
            return result
        except StructuredOutputValidationError as error:
            outcome = require_completed(error.ai_message, role)
            # langchain-ai/langchain#36290: the native parser concatenates commentary
            # and final JSON. Reuse the framework parser on the provider-marked final
            # phase, without another model call, while retaining all original items.
            if not isinstance(request.response_format, ProviderStrategy):
                raise
            final = final_answer_message(error.ai_message)
            if final is error.ai_message:
                raise ModelStageError(role, "invalid_schema", outcome) from error
            binding = ProviderStrategyBinding.from_schema_spec(request.response_format.schema_spec)
            try:
                parsed = binding.parse(final)
            except ValueError:
                raise ModelStageError(role, "invalid_schema", outcome) from error
            if coverage_required:
                return self.finalize_fields(
                    ModelResponse(result=[error.ai_message], structured_response=parsed),
                    request.state, role,
                )
            return ModelResponse(result=[error.ai_message], structured_response=(
                parsed.model_dump(mode="json") if hasattr(parsed, "model_dump") else parsed
            ))

    @staticmethod
    def finalize_fields(result, state, role):
        if result.structured_response is None:
            return result
        reply = assemble_requirement_blocks(result.structured_response,
                                            state["retrieval"]["procedure"])
        NativeCitationSchemaMiddleware.validate_coverage(reply, state, role)
        reply = render_form_fields(reply,
                                   state["retrieval"]["procedure"], state.get("seen_sources", {}))
        if not reply.get("rendered_form_fields"):
            return ModelResponse(result=result.result, structured_response=reply)
        messages = [m.model_copy(update={"additional_kwargs": {
            **m.additional_kwargs, "source_field_rendering": reply["rendered_form_fields"],
        }}) if m.type == "ai" else m for m in result.result]
        return ModelResponse(result=messages, structured_response=reply)

    @staticmethod
    def validate_coverage(reply, state, role):
        if reply is None:  # A tool call is not an answer.
            return
        plan = state.get("retrieval", {}).get("procedure", {})
        if (plan.get("version") != CONTRACT_VERSION
                or plan.get("status") not in {"ready", "incomplete"}):
            return
        reply = reply.model_dump() if hasattr(reply, "model_dump") else reply
        coverage = reply.get("requirement_coverage", {})
        indices = range(len(reply.get("blocks", [])))
        if (set(coverage) != {r["id"] for r in plan["requirements"]}
                or any(not values or any(i not in indices for i in values)
                       for values in coverage.values())):
            raise ModelStageError(role, "invalid_requirement_coverage")


class PhaseAwareJudge(BaseChatModel):
    """Adapt OpenEvals' structured-model interface to the framework native parser.

    Responses.parse can try to validate commentary as the requested Pydantic object.
    A strict JSON schema dict requests the raw response before final-phase validation.
    The actual generation is still performed by the delegated provider model once.
    """

    delegate: BaseChatModel
    role: str = "review"

    @property
    def _llm_type(self):
        return "framework_structured_judge"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("Use the structured judge interface")

    def with_structured_output(self, schema, **kwargs):
        if not (self.delegate.profile or {}).get("structured_output"):
            return self.delegate.with_structured_output(schema, **kwargs)
        return structured_stage(self.delegate, schema, self.role)
