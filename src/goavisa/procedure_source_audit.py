"""Required source-to-plan coverage, independent of the extractor's dispositions."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, ValidationError, create_model
from typing_extensions import TypeAliasType

from goavisa.model_outcomes import ModelStageError, value_hash
from goavisa.procedure_exclusions import (
    EXCLUSION_RULES,
    exclusion_evidence,
    exclusion_reference_schema,
    exclusion_schema,
    exclusion_unit_ids,
    resolve_exclusions,
)
from goavisa.procedure_forms import form_requirement_ids

SOURCE_COVERAGE_RULES = """Complete source_coverage FIRST, with one decision for EVERY
original unit, including units the plan did not select. Read its full original text in
context. Do not copy the extractor's classifications. For each unit choose:
* A nonempty array of existing requirement IDs only when their actual actions, actors,
  conditions and fields cover ALL applicable duties in that unit. A citation or a general
  related action is not semantic coverage. IDs must actually bind that unit through
  source_roles (governing, conditions, form_fields or supporting).
* A context/layout object for non-operative content, or excluded with a typed basis and
  original evidence. Context means definitions or supporting
  explanation, never an
  operative prerequisite, restriction, condition or completion duty. Layout means only
  presentation/document metadata. A list introduction is
  context when its subject, purpose and mandatory force are already preserved by the
  listed actions and it adds no omitted actor, restriction or condition. Explain that
  relationship; absence of a standalone requirement for the introduction is not a defect.
* An issues object for any material error. covered_by lists only duties correctly supported
  at THIS unit; issues records what remains wrong. Use the missing key for a genuinely
  absent duty. For an existing duty's wrong action, actor, qualifier, condition or order,
  use requirement_id, kind=wrong_requirement, and detail. The ID
  must bind this unit. Do not call a distorted existing duty a new missing duty.
  To exclude ONE existing duty as inapplicable while another duty at the same unit remains
  valid, use requirement_id, kind=wrong_applicability, and excluded with the SAME typed
  action/condition/evidence contract as a whole-unit exclusion. Free-text detail alone
  cannot authorize an applicability exclusion. Keep the other supported duty in covered_by.
  For an existing form use, use form_use_id, kind (missing_field, wrong_field or wrong_form),
  and detail at the original form unit. missing_field adds a label/role; wrong_field corrects
  an allocated label/role; wrong_form challenges the form's owning duty/applicability.
  A form not yet used is a missing duty/form. Describe distinct issues once each, even if
  other duties at this unit are correct. Never mark the same duty both covered and wrong.
At a unit that governs an existing duty or supplies one of its selected fields, give an
explicit verdict on EACH such duty: cover its ID or address a specific duty/form issue.
Whole-unit context, layout or exclusion is not a verdict on the selected action or field.
One paragraph can require a base action and condition a different, additional action;
excluding the additional action does not exclude the base action. A heading can contain
a fillable field; challenge that field explicitly if its allocation is wrong.
There is NO independent preparation_defects output. The server derives repair targets and
unchanged source evidence from these decisions. Exclusions use their typed grounds below.
Explain prerequisites even when no individual eligibility decision or calculation was
asked for. Explaining a governing condition and computing its personal result are different
tasks. No need to quote originals or rewrite the plan. Keep exclusion reasons brief and
specific. An unresolved user circumstance alone does not exclude a conditional branch.
Coverage of structural units does not require one displayed instruction per unit. A
definition/classification can be covered in another unit's operative duty and condition;
do not require a duplicate prerequisite or a verbatim introductory sentence.
Each requirement's source_roles preserves the preparation's explicit attribution:
governing owns the duty; conditions establish its triggers; form_fields bind the original
form labels/roles; supporting supplies additional context or explanation. These roles do
not assert semantic correctness, but supporting units need not each independently impose
the entire duty. Read the governing norm together with its conditions and supporting
evidence. Report a material unsupported action, actor, condition or field, not merely that
one additional citation does not repeat the whole duty. An irrelevant extra supporting
reference alone is not a missing or false obligation; contradictions and misattributed
fields remain defects. A unit may cover one duty and provide context to another.
""" + EXCLUSION_RULES


def source_decision_schema(plan, requirement_ids, *, form_use_ids=(), explicit_targets=False,
                           legacy_context=False,
                           exclusion_origin_ids=None):
    config = ConfigDict(extra="forbid")
    if not plan["requirements"] or not plan["bundle"]["units"]:
        raise ModelStageError("review", "empty_source_coverage_scope")
    suffix = value_hash([requirement_ids, form_use_ids, explicit_targets])[:12]
    if requirement_ids:
        rid = StrEnum(f"SourceCoveredRequirement_{suffix}",
                      {rid: rid for rid in requirement_ids})
        covered = list[rid]
    else:
        # No bound duty can cover this original. It still requires a substantive
        # missing/exclusion decision; the schema must not invent an association.
        covered = Annotated[list[str], Field(max_length=0)]
    issue = create_model("MissingSourceDuty", __config__=config,
                         missing=(str, Field(min_length=1)))
    if requirement_ids:
        issue |= create_model(f"SourceDutyError_{suffix}", __config__=config,
            requirement_id=(rid, ...),
            kind=(Literal["wrong_requirement"], ...),
            detail=(str, Field(min_length=1)))
        issue |= create_model(f"SourceDutyExclusion_{suffix}", __config__=config,
            requirement_id=(rid, ...), kind=(Literal["wrong_applicability"], ...),
            excluded=(exclusion_schema(plan["bundle"]), ...))
    if form_use_ids:
        issue |= create_model(f"SourceFormError_{suffix}", __config__=config,
            form_use_id=(Literal[tuple(form_use_ids)], ...),
            kind=(Literal["missing_field", "wrong_field", "wrong_form"], ...),
            detail=(str, Field(min_length=1)))
    errors = create_model(f"SourceIssues_{suffix}", __config__=config,
        covered_by=(covered, ...), issues=(list[issue], Field(min_length=1)))
    choice = (Annotated[covered, Field(min_length=1)] | errors
              if requirement_ids else errors)
    if explicit_targets and not legacy_context:
        return TypeAliasType(f"SourceCoverageDecision_{suffix}", choice)
    dependencies = StrEnum("ContextRequirement", {r["id"]: r["id"] for r in plan["requirements"]})
    choice |= create_model("SourceContext", __config__=config,
        context=(str, Field(min_length=1)),
        depends_on=(list[dependencies], Field(description=
            "Existing duties whose content makes this unit context instead of a separate duty. "
            "For an introduction covered by listed actions, select those duty IDs. Use [] only "
            "when the original is independently non-operative (e.g. a definition), regardless "
            "of what the plan contains. These are dependencies on content, not endorsements.")))
    if legacy_context:
        # Old completed audits carry no dependency declarations. Their opaque context
        # decisions are rechecked after any plan change; absence never means [].
        choice |= create_model("LegacySourceContext", __config__=config,
                               context=(str, Field(min_length=1)))
        # Read historical decisions verbatim, never offer the old ambiguous output
        # contract to a new generation or convert an old verdict into new approval.
        choice |= create_model(f"LegacyUncoveredSourceDuty_{suffix}", __config__=config,
            missing=(str, Field(min_length=1)), covered_by=(covered, ...))
    choice |= create_model("SourceExclusion_layout", __config__=config,
                           layout=(str, Field(min_length=1)))
    choice |= create_model("SourceExclusion", __config__=config,
                           excluded=(exclusion_schema(plan["bundle"]), ...))
    choice |= exclusion_reference_schema(plan["bundle"], exclusion_origin_ids)
    return TypeAliasType(f"SourceCoverageDecision_{suffix}", choice)


def source_decision_groups(plan, unit_ids=None):
    """Group identical native enums without expanding one schema per original unit."""
    selected = set(unit_ids) if unit_ids is not None else None
    groups = {}
    for unit in plan["bundle"]["units"]:
        uid = unit["id"]
        if selected is None or uid in selected:
            rids = tuple(sorted(r["id"] for r in plan["requirements"] if uid in r["unit_ids"]))
            groups.setdefault(rids, []).append(uid)
    return groups


def source_target_groups(plan, unit_ids=None):
    """Native addresses follow actual duty bindings and form document ownership."""
    units = {u["id"]: u for u in plan["bundle"]["units"]}
    critical = {uid for r in plan["requirements"] for uid in required_verdict_units(r)}
    groups = {}
    for rids, uids in source_decision_groups(plan, unit_ids).items():
        for uid in uids:
            forms = tuple(sorted(use["id"] for use in plan["form_uses"]
                                 if use["document_id"] == units[uid]["document_id"]))
            groups.setdefault((rids, forms, uid in critical), []).append(uid)
    return groups


def required_verdict_units(requirement):
    """Originals where the audit must judge this duty or one of its selected fields."""
    return {requirement["governing_unit_id"],
            *(field["unit_id"] for field in requirement["fields"])}


def source_coverage_schema(plan, unit_ids=None, *, legacy_context=False, exclusion_origin_ids=None):
    decisions = {}
    for (rids, forms, explicit), uids in source_target_groups(plan, unit_ids).items():
        decision = source_decision_schema(plan, rids, form_use_ids=forms,
                                         explicit_targets=explicit,
                                         legacy_context=legacy_context,
                                         exclusion_origin_ids=exclusion_origin_ids)
        decisions.update((uid, decision) for uid in uids)
    return create_model("OriginalUnitCoverage", __config__=ConfigDict(extra="forbid"), **{
        unit["id"]: (decisions[unit["id"]], ...) for unit in plan["bundle"]["units"]
        if unit["id"] in decisions
    })


def source_reconsideration_schema(plan, unit_ids, *, exclusion_origin_ids=None):
    """Bind the unit/decision pair in the provider schema, including explicit revisions."""
    # Preserve one shared $ref for the evidence enum across union variants. Otherwise
    # each variant repeats the entire original-unit list in the provider's input.
    unit_type = TypeAliasType("ReconsiderationEvidenceUnits", Annotated[
        list[Literal[tuple(u["id"] for u in plan["bundle"]["units"])]], Field(min_length=1),
    ])
    choices = []
    groups = source_target_groups(plan, unit_ids)
    for i, ((rids, forms, explicit), uids) in enumerate(groups.items()):
        choices.append(create_model(f"SourceReconsideration_{i}",
            __config__=ConfigDict(extra="forbid"),
            unit_id=(Literal[tuple(uids)], ...),
            decision=(source_decision_schema(plan, rids, form_use_ids=forms,
                                             explicit_targets=explicit,
                                             exclusion_origin_ids=exclusion_origin_ids), ...),
            reason=(str, Field(min_length=1)),
            evidence_unit_ids=(unit_type, ...)))
    choice = choices[0]
    for variant in choices[1:]:
        choice |= variant
    return choice


def form_issue_targets(uid, issue, plan):
    """Existing ownership locates field errors, including reviewed form groups."""
    if "form_use_id" not in issue or issue["kind"] == "missing_field":
        return set()
    use = next(use for use in plan["form_uses"] if use["id"] == issue["form_use_id"])
    if issue["kind"] == "wrong_form":
        return {use["owner_requirement_id"]}
    owners = form_requirement_ids(use)
    return {r["id"] for r in plan["requirements"] if r["id"] in owners
            and any(f["unit_id"] == uid or f["role"] and f["role"]["unit_id"] == uid
                    for f in r["fields"])}


def decision_defects(uid, check, plan):
    """Compile one typed decision, without classifying or interpreting its free text."""
    if not isinstance(check, dict) or "issues" not in check:
        return []
    uses = {use["id"]: use for use in plan["form_uses"]}
    defects = []
    seen = set()
    for issue in check["issues"]:
        detail = issue.get("missing", issue.get("detail",
            issue.get("excluded", {}).get("explanation", "")))
        address = ("missing", issue["missing"]) if "missing" in issue else (
            ("duty", issue["requirement_id"]) if "requirement_id" in issue
            else ("form", issue["form_use_id"], issue["kind"]))
        if address in seen or not detail.strip():
            raise ModelStageError("review", "conflicting_source_issues", {"unit_id": uid})
        seen.add(address)
        kind, rids, basis = "missing_requirement", [], "missing_source_duty"
        unit_ids, user_quote, grounds = [uid], None, {}
        if "requirement_id" in issue:
            kind, rids, basis = issue["kind"], [issue["requirement_id"]], "source_contradiction"
            if rids[0] in check["covered_by"]:
                raise ModelStageError("review", "conflicting_source_issues", {"unit_id": uid})
            if issue["kind"] == "wrong_applicability":
                exclusion = issue.get("excluded", {})
                exclusion_evidence(exclusion, uid, plan["bundle"], "review")
                basis = {"different_outcome": "different_process",
                         "contradicted_condition": "source_contradiction",
                         "explicit_user_constraint": "explicit_user_exclusion"}[exclusion["basis"]]
                user_quote = exclusion.get("user_quote")
                unit_ids += sorted(exclusion_unit_ids(exclusion, uid) - {uid})
                grounds = {"exclusion": exclusion}
        elif "form_use_id" in issue:
            use = uses[issue["form_use_id"]]
            targets = form_issue_targets(uid, issue, plan)
            if (targets.intersection(check["covered_by"])
                    or issue["kind"] == "wrong_field" and not targets):
                raise ModelStageError("review", "conflicting_source_issues", {"unit_id": uid})
            if issue["kind"] != "missing_field":
                kind, basis = "wrong_scope", "source_contradiction"
            if issue["kind"] == "wrong_form":
                rids = [use["owner_requirement_id"]]
        defects.append({"kind": kind, "requirement_ids": rids, "unit_ids": unit_ids,
            "basis": basis, "user_quote": user_quote, "detail": detail, **grounds,
            **({"form_use_id": issue["form_use_id"], "form_issue": issue["kind"]}
               if "form_use_id" in issue else {})})
    return defects


def source_coverage_defects(checks, plan):
    """Validate revision-bound bindings; turn declared omissions into repairable defects."""
    try:
        checks = source_coverage_schema(plan, legacy_context=True).model_validate(
            checks).model_dump(mode="json")
    except ValidationError as error:
        raise ModelStageError("review", "invalid_source_coverage") from error
    units = {u["id"]: u for u in plan["bundle"]["units"]}
    requirements = {r["id"]: r for r in plan["requirements"]}
    exclusions = resolve_exclusions(checks, "review")
    defects = []
    for uid, check in checks.items():
        rids = check if isinstance(check, list) else check.get("covered_by", [])
        if (len(rids) != len(set(rids))
                or isinstance(check, dict) and "depends_on" in check
                and len(check["depends_on"]) != len(set(check["depends_on"]))
                or any(uid not in requirements[rid]["unit_ids"] for rid in rids)):
            raise ModelStageError("review", "invalid_source_coverage_binding", {"unit_id": uid})
        if isinstance(check, list):
            continue
        if "issues" in check:
            for defect in decision_defects(uid, check, plan):
                defect["evidence"] = [{"unit_id": key, "quote": units[key]["text"]}
                                      for key in defect["unit_ids"]]
                defects.append(defect)
        elif uid in exclusions:
            exclusion_evidence(exclusions[uid][1], uid, plan["bundle"], "review")
        elif "missing" not in check:
            if not next(iter(check.values())).strip():
                raise ModelStageError("review", "invalid_source_exclusion", {"unit_id": uid})
        else:
            if not check["missing"].strip():
                raise ModelStageError("review", "invalid_source_coverage", {"unit_id": uid})
            defects.append({
                "kind": "missing_requirement", "requirement_ids": rids, "unit_ids": [uid],
                "basis": "missing_source_duty", "user_quote": None, "detail": check["missing"],
                "evidence": [{"unit_id": uid, "quote": units[uid]["text"]}],
            })
    # A missing verdict is an incomplete audit, not an inferred content defect.
    # Historical whole-unit decisions remain readable but cannot authorize repair of
    # a different action/field merely because it is bound to the same paragraph.
    unresolved = []
    for rid, requirement in requirements.items():
        for uid in sorted(required_verdict_units(requirement)):
            check = checks[uid]
            if isinstance(check, list) and rid in check:
                continue
            if isinstance(check, dict) and rid in check.get("covered_by", []):
                continue
            if isinstance(check, dict) and "issues" in check:
                if any(issue.get("requirement_id") == rid for issue in check["issues"]):
                    continue
                if any(rid in form_issue_targets(uid, issue, plan) for issue in check["issues"]):
                    continue
            unresolved.append({"requirement_id": rid, "unit_id": uid})
    if unresolved:
        raise ModelStageError("review", "incomplete_source_verdict", {
            "unresolved_targets": unresolved, "declared_defects": defects,
        })
    return defects
