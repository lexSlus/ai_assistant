"""Source-bound procedure contract, prepared independently of the answer."""

from collections import Counter
from enum import StrEnum
from typing import Literal

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator
from typing_extensions import TypeAliasType

from goavisa.model_outcomes import ModelStageError, structured_stage, value_hash
from goavisa.procedure_exclusions import (
    EXCLUSION_RULES,
    Exclusion,
    exclusion_evidence,
    exclusion_reference_schema,
    exclusion_schema,
    exclusion_unit_ids,
    resolve_exclusions,
)
from goavisa.procedure_fields import FormFieldBinding, compile_form_fields
from goavisa.procedure_forms import (
    FormUse,
    assign_form_fields,
    compile_form_uses,
    form_requirement_ids,
    validate_form_uses,
)
from goavisa.procedure_policy import (
    APPLICABILITY_RULES,
    SourceGap,
    SourceWitness,
    valid_source_witnesses,
)

CONTRACT_VERSION = 13


class NonOperativeKind(StrEnum):
    UNASSESSED = "unassessed"
    CONTEXT = "context"
    LAYOUT = "layout"
    UNKNOWN = "unknown"


class Requirement(BaseModel):
    governing_unit_id: str
    unit_ids: list[str]
    order: float = Field(ge=0, allow_inf_nan=False, description=
        "Logical presentation position, independent of source order. Use spaced numbers; "
        "a local repair may insert a fractional position between retained duties.")
    action: str
    actor: str | None
    condition: str | None
    condition_kind: Literal["unconditional", "conditional", "unknown"]
    condition_evidence: list[SourceWitness]
    kind: Literal["action", "field", "prerequisite", "completion"]
    fields: list[FormFieldBinding]
    form_group_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def include_field_sources(self):
        # Nested bindings already declare these dependencies. Do not ask the model
        # to copy the same IDs into an unrelated list and then penalize a mismatch.
        self.unit_ids = list(dict.fromkeys([
            *self.unit_ids, *(f.unit_id for f in self.fields),
            *(f.role.unit_id for f in self.fields if f.role is not None),
        ]))
        return self


class Disposition(BaseModel):
    unit_ids: list[str]
    kind: Literal["operative", "context", "layout", "independent", "unknown", "unassessed"]
    reason: str
    exclusion: Exclusion | None = None
    exclusion_origin: str | None = None


class ReferenceDecision(BaseModel):
    reference_id: str
    applicability: Literal["required", "independent", "unresolved"]
    reason: str


class ProcedureRequirements(BaseModel):
    requirements: list[Requirement]
    dispositions: list[Disposition]
    references: list[ReferenceDecision]
    limitations: list[SourceGap]
    form_uses: list[FormUse]


def requirement_id(requirement):
    # Presentation order does not change a duty's identity or its form allocations.
    return "r_" + value_hash({k: v for k, v in requirement.items()
                             if k not in {"id", "source_ids", "order"}})[:16]


def selected_duty_schema(source_type):
    return create_model("SelectedDuty", __config__=ConfigDict(extra="forbid"),
                        support_unit_ids=(list[source_type], Field(description=
                            "Additional originals needed for this duty. Field duties must cite "
                            "the clause requiring their form. The server adds field sources."
                        )),
                        **{name: (Requirement.model_fields[name].annotation, ...)
                           for name in ("action", "actor", "condition", "condition_kind", "kind")},
                        order=(float, Requirement.model_fields["order"]),
                        condition_evidence=(list[source_type], Field(description=
                            "Original unit IDs establishing the condition, or [] if unconditional. "
                            "The server copies exact text; never generate evidence quotations.")))


def nonoperative_schema(bundle, unit_ids, source_ids=None):
    excluded = create_model("ExcludedUnit", __config__=ConfigDict(extra="forbid"),
                            excluded=(exclusion_schema(bundle, source_ids or unit_ids), ...))
    return TypeAliasType("NonOperativeUnitDecision",
        NonOperativeKind | excluded | exclusion_reference_schema(bundle, unit_ids))


def preparation_schema(bundle, scope=None):
    """A unit either owns duties or is non-operative; evidence selects immutable originals."""
    from functools import reduce
    from operator import or_

    from goavisa.procedure_forms import owned_form_schemas

    unit_ids = tuple(scope["unit_ids"] if scope else (u["id"] for u in bundle["units"]))
    source_ids = tuple(scope.get('source_unit_ids', unit_ids) if scope else unit_ids)
    reference_ids = (scope["reference_ids"] if scope else [r["id"] for r in bundle["references"]])
    if not unit_ids:
        raise ModelStageError("procedure", "empty_preparation_scope")
    # An enum is emitted once in $defs. Repeating a Literal of every ID in each
    # reference field needlessly multiplies the provider's input schema.
    uid = StrEnum("SourceUnit", {key: key for key in source_ids})
    config = ConfigDict(extra="forbid")
    duty = selected_duty_schema(uid)
    non_operative = nonoperative_schema(bundle, unit_ids, source_ids)
    forms_by_unit = owned_form_schemas(bundle, source_ids, uid)
    decisions = {}
    decision_types = {}
    for key in unit_ids:
        forms = tuple(forms_by_unit.get(key, []))
        # Units with the same available forms share native definitions instead of
        # duplicating the duty schema once per paragraph.
        if forms not in decision_types:
            i = len(decision_types)
            owned = create_model(f"DutyWithForms{i}", __base__=duty,
                forms=(list[reduce(or_, forms)] if forms else list[str],
                       Field(max_length=None if forms else 0, description=
                             "Forms required by THIS duty. Nested fields inherit its owner and "
                             "condition. Use [] when this duty does not require a form.")))
            operative = create_model(f"OperativeUnit{i}", __config__=config,
                requirements=(list[owned], Field(min_length=1)))
            decision_types[forms] = TypeAliasType(f"UnitDecision{i}", non_operative | operative)
        decisions[key] = decision_types[forms]
    # Referenced reviewed templates supply document facts, not a second independent
    # inventory of duties. Direct/primary form questions can still own instructions.
    referenced = {did for r in bundle["references"] for did in r["candidate_document_ids"]}
    templates = (set(bundle.get("reviewed_forms", {})) & referenced
                 - set(bundle["primary_document_ids"]))
    template_units = {u["id"] for u in bundle["units"] if u["document_id"] in templates}
    units = create_model("UnitDecisions", __config__=config, **{
        key: (Literal['context', 'layout'] if key in template_units else decisions[key], ...)
        for key in unit_ids
    })
    decision = create_model("ReferenceApplicability", __config__=config,
                            applicability=(Literal["required", "independent", "unresolved"], ...),
                            reason=(str, ...))
    references = create_model("ReferenceDecisions", __config__=config, **{
        key: (decision, ...) for key in reference_ids
    })
    gap = create_model("SelectedGap", __config__=config,
                       kind=(SourceGap.model_fields["kind"].annotation, ...),
                       evidence=(list[uid], Field(min_length=1)), detail=(str, ...))
    return create_model("PreparedSourceDecisions", __config__=config,
                        units=(units, ...), references=(references, ...),
                        limitations=(list[gap], ...))


def compile_preparation(value, bundle, scope=None):
    """Project the typed wire result into shared state; never infer or add a model duty."""
    from goavisa.procedure_forms import owned_form_use

    if hasattr(value, "model_dump"):
        value = value.model_dump()
    value = preparation_schema(bundle, scope).model_validate(value).model_dump(mode="json")
    units = {u["id"]: u for u in bundle["units"]}

    def witnesses(ids):
        if any(value_hash(units[uid]["text"]) != units[uid]["text_hash"] for uid in ids):
            raise ModelStageError("procedure", "source_revision_mismatch")
        return [{"unit_id": uid, "quote": units[uid]["text"]} for uid in dict.fromkeys(ids)]

    exclusions = resolve_exclusions(value["units"], "procedure")
    requirements, dispositions, addresses, form_uses = [], [], {}, []
    for uid, decision in value["units"].items():
        duties = decision.get("requirements", []) if isinstance(decision, dict) else []
        origin, exclusion = exclusions.get(uid, (None, None))
        dispositions.append({"unit_ids": [uid], "kind": "operative" if duties else
                             "independent" if exclusion else decision,
                             "reason": "", "exclusion": exclusion, "exclusion_origin": origin})
        for index, duty in enumerate(duties):
            evidence = witnesses(duty["condition_evidence"])
            requirement = Requirement.model_validate({
                **{key: val for key, val in duty.items()
                   if key not in {"support_unit_ids", "condition_evidence", "forms"}},
                "governing_unit_id": uid,
                "unit_ids": list(dict.fromkeys([uid, *duty["support_unit_ids"],
                                                *duty["condition_evidence"]])),
                "condition_evidence": evidence,
                "fields": [], "form_group_ids": [],
            }).model_dump()
            requirements.append(requirement)
            addresses[(uid, index)] = requirement
            form_uses.extend(owned_form_use(form, uid, index) for form in duty["forms"])
    assign_form_fields(form_uses, bundle, addresses)
    for requirement in requirements:
        requirement.update(Requirement.model_validate(requirement).model_dump())
        requirement["id"] = requirement_id(requirement)
    return {"requirements": requirements, "dispositions": dispositions,
            "form_uses": compile_form_uses(form_uses, addresses),
            "references": [{"reference_id": rid, **decision}
                           for rid, decision in value["references"].items()],
            "limitations": [{**gap, "unit_ids": list(dict.fromkeys(gap["evidence"])),
                              "evidence": witnesses(gap["evidence"])}
                             for gap in value["limitations"]]}


def procedure_extractor(model, bundle):
    from goavisa.procedure_extraction import partitioned_extractor

    return partitioned_extractor(model, bundle)


def preparation_repair_scope(plan, bundle):
    """Close over owning clauses/forms, without making shared context an editable duty."""
    units = {u["id"] for u in bundle["units"]}
    requirements = {r["id"]: r for r in plan["requirements"]}
    affected = set()
    for defect in plan.get("preparation_defects", []):
        affected.update(defect["unit_ids"])
        for rid in defect["requirement_ids"]:
            if rid not in requirements:
                raise ModelStageError("procedure", "invalid_repair_target")
            affected.update(requirements[rid]["unit_ids"])
    if not affected or not affected <= units:
        raise ModelStageError("procedure", "invalid_repair_target")
    # Close over both duties and gaps so neither loses part of its source binding.
    while True:
        expanded = affected | {uid for gap in plan.get("limitations", [])
                               if affected.intersection(gap["unit_ids"])
                               for uid in gap["unit_ids"]}
        expanded |= {uid for r in requirements.values()
                     if r["governing_unit_id"] in expanded for uid in r["unit_ids"]}
        for disposition in plan["dispositions"]:
            if disposition.get("exclusion"):
                for owner in disposition["unit_ids"]:
                    dependencies = exclusion_unit_ids(disposition["exclusion"], owner)
                    dependencies.add(disposition["exclusion_origin"])
                    if expanded.intersection(dependencies):
                        expanded.update(dependencies)
        for use in plan["form_uses"]:
            related = form_requirement_ids(use)
            # A missing template field may not yet bind any duty and an inline form
            # need not have a separate reference. Follow its explicit use to the owner.
            if any(u["id"] in expanded and u["document_id"] == use["document_id"]
                   for u in bundle["units"]):
                expanded.update(requirements[rid]["governing_unit_id"] for rid in related)
            if any(requirements[rid]["governing_unit_id"] in expanded for rid in related):
                expanded.update(uid for rid in related for uid in requirements[rid]["unit_ids"])
                expanded.update(u["id"] for u in bundle["units"]
                                if u["document_id"] == use["document_id"])
        for reference in bundle["references"]:
            referenced_units = {u["id"] for u in bundle["units"]
                                if u["document_id"] in reference["candidate_document_ids"]}
            if reference["unit_id"] in expanded or expanded.intersection(referenced_units):
                expanded.add(reference["unit_id"])
                expanded.update(referenced_units)
        if expanded == affected:
            break
        affected = expanded
    return {
        "unit_ids": sorted(affected),
        "reference_ids": sorted(r["id"] for r in bundle["references"]
                                if r["unit_id"] in affected),
    }


def procedure_repair(model, plan, bundle):
    """Native structured patch: unchanged duties are preserved by the server."""
    from goavisa.procedure_delta import REPAIR_RULES, repair_schema

    schema = repair_schema(plan, bundle)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=REPAIR_RULES + APPLICABILITY_RULES + EXCLUSION_RULES),
        ("human", "{evidence}"),
    ])
    return prompt | structured_stage(model, schema, "procedure", preserve_refs=True)


def preparation_repair_payload(plan, bundle):
    from goavisa.procedure_delta import delta_context
    from goavisa.procedure_evidence import model_bundle

    scope = preparation_repair_scope(plan, bundle)
    affected = set(scope["unit_ids"])
    document_ids = {u["document_id"] for u in bundle["units"] if u["id"] in affected}
    for reference in bundle["references"]:
        if reference["id"] in scope["reference_ids"]:
            document_ids.update(reference["candidate_document_ids"])
    # Whole affected originals and their referenced forms preserve clause context.
    # Unchanged independent documents stay in the checkpoint and the final audit.
    originals = model_bundle({
        **bundle,
        "documents": [d for d in bundle["documents"] if d["document_id"] in document_ids],
        "units": [u for u in bundle["units"] if u["document_id"] in document_ids],
        "references": [r for r in bundle["references"] if r["id"] in scope["reference_ids"]],
    })
    return {"originals": originals, "repair_scope": scope, **delta_context(plan, bundle),
            "current_requirements": [r for r in plan["requirements"]
                                     if r["governing_unit_id"] in affected],
            "current_form_uses": [use for use in plan["form_uses"]
                                  if any(r["id"] in form_requirement_ids(use)
                                         and r["governing_unit_id"] in affected
                                         for r in plan["requirements"])],
            "current_limitations": [g for g in plan["limitations"]
                                    if affected.intersection(g["unit_ids"])],
            "retained_order": [{k: r[k] for k in ("id", "order", "action")}
                               for r in plan["requirements"]
                               if r["governing_unit_id"] not in affected]}


def apply_preparation_patch(plan, patch, bundle):
    from goavisa.procedure_delta import apply_delta

    return apply_delta(plan, patch, bundle)


def validate_requirements(plan, bundle):
    if hasattr(plan, "model_dump"):
        plan = plan.model_dump()
    if "units" in plan:
        plan = compile_preparation(plan, bundle)
    if isinstance(plan.get("dispositions"), dict):
        plan = {**plan, "dispositions": [
            {"unit_ids": [uid], "kind": kind, "reason": ""}
            for uid, kind in plan["dispositions"].items()
        ]}
    plan = ProcedureRequirements.model_validate(plan).model_dump()
    dispositions = {uid: d for d in plan["dispositions"] for uid in d["unit_ids"]}
    for disposition in plan["dispositions"]:
        exclusion = disposition["exclusion"]
        origin = disposition["exclusion_origin"]
        if ((disposition["kind"] == "independent") != (exclusion is not None)
                or (exclusion is None) != (origin is None)):
            raise ModelStageError("procedure", "missing_exclusion_basis")
        if exclusion:
            target = dispositions.get(origin, {})
            if (target.get("exclusion_origin") != origin or target.get("exclusion") != exclusion):
                raise ModelStageError("procedure", "invalid_exclusion_reference")
            for owner in disposition["unit_ids"]:
                exclusion_evidence(exclusion, owner, bundle, "procedure")
    units = {u["id"]: u for u in bundle["units"]}
    assigned = [uid for d in plan["dispositions"] for uid in d["unit_ids"]]
    operative = {uid for d in plan["dispositions"] if d["kind"] == "operative"
                 for uid in d["unit_ids"]}
    contextual = {uid for d in plan["dispositions"]
                  if d["kind"] in {"context", "layout", "unassessed"}
                  for uid in d["unit_ids"]}
    bound = {uid for r in plan["requirements"] for uid in r["unit_ids"]}
    references = {r["id"]: r for r in bundle["references"]}
    reference_ids = [r["reference_id"] for r in plan["references"]]
    unanchored = [i for i, r in enumerate(plan["requirements"])
                  if r["governing_unit_id"] not in operative
                  or r["governing_unit_id"] not in r["unit_ids"]]
    invalid_conditions = [i for i, r in enumerate(plan["requirements"])
                          if (r["condition_kind"] == "conditional" and not
                              valid_source_witnesses(r["condition_evidence"], units, r["unit_ids"]))
                          or (r["condition_kind"] == "unconditional" and r["condition_evidence"])]
    invalid_gaps = [i for i, g in enumerate(plan["limitations"])
                    if not g["unit_ids"] or not set(g["unit_ids"]) <= units.keys()
                    or not g["detail"].strip()
                    or not valid_source_witnesses(g["evidence"], units, g["unit_ids"])]
    invalid = (Counter(assigned) != Counter(units.keys()) or not operative <= bound
               or not bound <= operative | contextual or bool(unanchored)
               or bool(invalid_conditions) or bool(invalid_gaps)
               or Counter(reference_ids) != Counter(references.keys())
               or any(not r["unit_ids"] or not r["action"].strip()
                      or (r["condition_kind"] == "conditional" and not r["condition"])
                      or (r["condition_kind"] == "unconditional" and r["condition"] is not None)
                      for r in plan["requirements"]))
    if invalid:
        raise ModelStageError("procedure", "invalid_bindings", {
            "unbound_operative_units": sorted(operative - bound),
            "inadmissible_requirement_units": sorted(bound - operative - contextual),
            "requirements_without_operative_units": unanchored,
            "invalid_condition_evidence": invalid_conditions,
            "invalid_limitations": invalid_gaps,
            "missing_units": sorted(units.keys() - set(assigned)),
            "unexpected_units": sorted(set(assigned) - units.keys()),
            "reference_coverage_valid": Counter(reference_ids) == Counter(references.keys()),
            "preparation_candidate": plan,
            "bundle": bundle,
        })
    unresolved = [r for r in plan["references"] if r["applicability"] == "unresolved"
                  or (r["applicability"] == "required"
                      and references[r["reference_id"]]["identity_status"] != "candidate")]
    unknown = [d for d in plan["dispositions"] if d["kind"] == "unknown"]
    for requirement in plan["requirements"]:
        requirement["id"] = requirement_id(requirement)
        requirement["source_ids"] = sorted({sid for uid in requirement["unit_ids"]
                                             for sid in units[uid]["source_ids"]})
    if len({r["id"] for r in plan["requirements"]}) != len(plan["requirements"]):
        raise ModelStageError("procedure", "duplicate_requirement")
    plan["form_uses"] = validate_form_uses(plan, bundle)
    uncertain = any(r["condition_kind"] == "unknown" for r in plan["requirements"])
    for i, gap in enumerate(plan["limitations"]):
        gap["id"] = f"g{i + 1}"
    result = {"version": CONTRACT_VERSION, "bundle": bundle, **plan,
              "form_fields": compile_form_fields(plan["requirements"], units),
              "status": "ready" if not (unresolved or unknown or plan["limitations"]
                                        or uncertain or not plan["requirements"])
              else "incomplete"}
    result["hash"] = value_hash(result)
    return result


def require_prepared_procedure(state, reply):
    initial = state.get("retrieval", {})
    if initial.get("prepared_procedure_required") and reply.status == "resolved":
        plan = initial.get("procedure", {})
        primary = sorted(initial.get("research_scope", {}).get("primary_document_ids", []))
        if (plan.get("version") != CONTRACT_VERSION or plan.get("status") != "ready"
                or plan.get("bundle", {}).get("primary_document_ids") != primary
                or plan.get("bundle", {}).get("publication_id") != initial.get("publication_id")):
            from goavisa.answer_review import AnswerReviewError

            raise AnswerReviewError("procedure_preparation_incomplete")
