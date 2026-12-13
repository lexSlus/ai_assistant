"""Source-bound grounds for excluding a duty, shared by preparation and audit."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, create_model
from typing_extensions import TypeAliasType

from goavisa.model_outcomes import ModelStageError, value_hash
from goavisa.procedure_policy import verified_constraint_quotes

Text = Annotated[str, Field(min_length=1)]


class SourceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Text
    unit_ids: list[str] = Field(min_length=1)


class DifferentOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: Literal["different_outcome"]
    action: Text
    condition: SourceClaim | None
    requested_outcome: Text
    excluded_outcome: SourceClaim
    explanation: Text


class ContradictedCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: Literal["contradicted_condition"]
    action: Text
    condition: SourceClaim
    contradicting_fact: SourceClaim
    explanation: Text


class UserExclusion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: Literal["explicit_user_constraint"]
    action: Text
    condition: SourceClaim | None
    user_quote: Text
    explanation: Text


Exclusion = TypeAliasType("Exclusion", DifferentOutcome | ContradictedCondition | UserExclusion)

EXCLUSION_RULES = """
To exclude an operative source duty use excluded, with its action and source condition
(null only if the source imposes no condition). The keyed original owns the action.
Choose a typed basis: different_outcome identifies the requested outcome and a genuinely
separate outcome established by originals; contradicted_condition identifies the condition
AND a positive source fact ruling it out; explicit_user_constraint selects an exact verified
user quote. It is available only when the task contains such constraints.
A narrower use, subtype, prerequisite or conditional means of reaching the SAME outcome
does not establish a different outcome. An unknown trigger is not a contradicted trigger.
For category exclusions, the contradicting fact must establish all defining attributes of
the requested subject, not merely repeat a definition with unstated qualifiers. If no
exclusion basis is established, preserve the duty conditionally (or report it missing).
SourceClaim.text states the claim briefly; unit_ids select the originals establishing it.
The server binds their exact text and revisions; do not copy long quotations. Explain the
relationship, not just a topic difference. context/layout are only non-operative content,
never alternative ways of omitting a prerequisite, restriction or conditional duty.
When several units share EXACTLY the same exclusion basis, define excluded once at an
owning original and use same_exclusion_as with that unit's ID for the others. It must point
directly to an excluded decision, never to another alias. Read each unit before reusing a
basis; a shared subject alone does not establish shared actions, conditions or applicability.
Unrelated definitions and descriptive specifications may be context; they do not require
inventing an operative duty merely to exclude it.
"""


def exclusion_schema(bundle, unit_ids=None):
    """Use one shared native enum for the available evidence, without topic rules."""
    ids = tuple(unit_ids if unit_ids is not None else (u["id"] for u in bundle["units"]))
    source_ids = TypeAliasType("ExclusionSourceIds", Annotated[
        list[Literal[ids]], Field(min_length=1),
    ])
    claim = create_model("BoundSourceClaim", __base__=SourceClaim,
                         unit_ids=(source_ids, ...))
    different = create_model("BoundDifferentOutcome", __base__=DifferentOutcome,
                             condition=(claim | None, ...), excluded_outcome=(claim, ...))
    contradicted = create_model("BoundContradictedCondition", __base__=ContradictedCondition,
                               condition=(claim, ...), contradicting_fact=(claim, ...))
    choice = different | contradicted
    quotes = sorted(verified_constraint_quotes(bundle))
    if quotes:
        user = create_model("BoundUserExclusion", __base__=UserExclusion,
                            condition=(claim | None, ...), user_quote=(Literal[tuple(quotes)], ...))
        choice |= user
    return TypeAliasType("BoundExclusion", choice)


def exclusion_unit_ids(exclusion, owner):
    return {owner, *(uid for key in ("condition", "excluded_outcome", "contradicting_fact")
                     for uid in (exclusion.get(key) or {}).get("unit_ids", []))}


def exclusion_reference_schema(bundle, unit_ids=None):
    ids = tuple(unit_ids if unit_ids is not None else (u["id"] for u in bundle["units"]))
    return create_model("SharedSourceExclusion", __config__=ConfigDict(extra="forbid"),
                        same_exclusion_as=(Literal[ids], ...))


def resolve_exclusions(decisions, role):
    """Resolve one-hop native references; no invented bases, alias chains or cycles."""
    resolved = {}
    for uid, decision in decisions.items():
        if not isinstance(decision, dict):
            continue
        if "excluded" in decision:
            resolved[uid] = (uid, decision["excluded"])
        elif "same_exclusion_as" in decision:
            origin = decision["same_exclusion_as"]
            target = decisions.get(origin)
            if origin == uid or not isinstance(target, dict) or "excluded" not in target:
                raise ModelStageError(role, "invalid_exclusion_reference", {"unit_id": uid})
            resolved[uid] = (origin, target["excluded"])
    return resolved


def exclusion_evidence(exclusion, owner, bundle, role):
    """Validate evidence identity, not the truth of the model's semantic inference."""
    try:
        exclusion = TypeAdapter(Exclusion).validate_python(exclusion).model_dump(mode="json")
    except ValidationError as error:
        raise ModelStageError(role, "invalid_exclusion_basis", {"unit_id": owner}) from error
    units = {u["id"]: u for u in bundle["units"]}
    ids = exclusion_unit_ids(exclusion, owner)
    if not ids <= units.keys():
        raise ModelStageError(role, "invalid_exclusion_evidence", {"unit_id": owner})
    for key in ("condition", "excluded_outcome", "contradicting_fact"):
        claim = exclusion.get(key)
        if claim and (not claim["text"].strip()
                      or len(claim["unit_ids"]) != len(set(claim["unit_ids"]))):
            raise ModelStageError(role, "invalid_exclusion_evidence", {"unit_id": owner})
    if (not exclusion["action"].strip() or not exclusion["explanation"].strip()
            or (exclusion["basis"] == "different_outcome"
                and not exclusion["requested_outcome"].strip())
            or (exclusion["basis"] == "explicit_user_constraint"
                and exclusion["user_quote"] not in verified_constraint_quotes(bundle))):
        raise ModelStageError(role, "invalid_exclusion_basis", {"unit_id": owner})
    if any(value_hash(units[uid]["text"]) != units[uid]["text_hash"] for uid in ids):
        raise ModelStageError(role, "source_revision_mismatch", {"unit_id": owner})
    return {"decision_hash": value_hash(exclusion),
            "task_hash": value_hash({k: bundle.get(k) for k in (
                "question", "resolved_task", "conversation_context",
            )}),
            "units": {uid: {k: units[uid][k] for k in (
                "document_id", "revision_id", "text_hash",
            )} for uid in sorted(ids)}}
