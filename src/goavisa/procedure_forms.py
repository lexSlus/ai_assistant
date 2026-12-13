"""A form use owns field allocation; duties cannot independently copy whole forms."""

from collections import Counter, defaultdict
from enum import StrEnum
from functools import reduce
from operator import or_
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, create_model

from goavisa.model_outcomes import ModelStageError, value_hash
from goavisa.procedure_fields import FormFieldBinding
from goavisa.procedure_policy import SourceWitness


class OwnedField(FormFieldBinding):
    requirement_id: str


class FormUse(BaseModel):
    document_id: str
    reference_id: str | None
    owner_requirement_id: str
    group_owners: dict[str, str | None]
    fields: list[OwnedField]


def form_requirement_ids(use):
    return {use["owner_requirement_id"],
            *(rid for rid in use["group_owners"].values() if rid is not None),
            *(f["requirement_id"] for f in use["fields"])}


def form_use_schema(bundle, unit_ids, source_type, *, address_type=None):
    """Bind extraction's form, reference and owning clause in native union variants.

    Repair addresses refer to existing or newly generated duties, whose governing clause
    can change in that same patch. Their final cross-references are validated atomically.
    """
    config = ConfigDict(extra="forbid")
    address = address_type or create_model("DutyAddress", __config__=config,
                           unit_id=(source_type, ...),
                           requirement_index=(int, Field(ge=0, description=
                               "Zero-based index in that source unit's requirements list.")))
    variants = []
    for i, document in enumerate(bundle["documents"]):
        did = document["document_id"]
        reviewed = bundle.get("reviewed_forms", {}).get(did)
        if reviewed and reviewed['decisions']['kind'] != 'form':
            continue
        selected = [u["id"] for u in bundle["units"]
                    if u["document_id"] == did and u["id"] in unit_ids]
        if not selected:
            continue
        uid = StrEnum(f"Form{i}Unit", {key: key for key in selected})
        role = create_model(f"Form{i}Role", __base__=SourceWitness, __config__=config,
                            unit_id=(uid, ...))
        bindings = []
        for kind in ('text', 'table'):
            ids = tuple(u['id'] for u in bundle['units']
                        if u['id'] in selected and u['kind'] == kind)
            if ids:
                bindings.append(create_model(f'Form{i}{kind}Field', __base__=FormFieldBinding,
                    __config__=config, unit_id=(Literal[ids], ...), role=(role | None, ...),
                    labels=(list[str], Field(min_length=1 if kind == 'text' else 0,
                                            max_length=0 if kind == 'table' else None)),
                    requirement=(address, ...)))
        binding = reduce(or_, bindings)
        groups = reviewed["groups"] if reviewed else {}
        # Local repair may only select a group when all its source dependencies are in scope.
        groups = {gid: f for gid, f in groups.items()
                  if {f["unit_id"], *([f["role"]["unit_id"]] if f["role"] else [])}
                  <= set(unit_ids)}
        owners = create_model(f"Form{i}GroupOwners", __config__=config,
                              __doc__="Assign each reviewed group to ONE related duty, or null "
                                      "if inapplicable. Signing stays inside the same form use.",
                              **{gid: (address | None, ...) for gid in groups})
        refs = [r["id"] for r in bundle["references"]
                if did in r["candidate_document_ids"] and r["unit_id"] in unit_ids]
        if not refs and not reviewed:
            continue  # An arbitrary policy paragraph is not an identified inline form.
        ref_type = StrEnum(f"Form{i}Reference", {key: key for key in refs}) if refs else None
        fields = dict(
            document_id=(Literal[did], ...),
            group_owners=(owners, ...),
            fields=(list[binding], Field(min_length=None if reviewed else 1,
                max_length=0 if reviewed else None, description=
                "Only for an unreviewed form: original fields with their responsible duty. "
                "For reviewed forms use group_owners and fields=[].")),
        )
        if address_type is not None:
            selected_ref = (ref_type | None if reviewed else ref_type) if refs else type(None)
            variants.append(create_model(f"SelectedFormUse{i}", __config__=config, **fields,
                reference_id=(selected_ref, Field(description=
                    "Original reference requiring THIS document; null only for an inline/direct "
                    "form instruction with no parsed reference in the owning clause.")),
                owner=(address, ...)))
            continue
        references = [r for r in bundle["references"]
                      if r["id"] in refs and r["identity_status"] == "candidate"]
        choices = [(r["id"], [r["unit_id"]]) for r in references]
        # Null is possible only for a direct instruction inside this document, and
        # never to evade a parsed reference in the owning clause.
        referenced = {r["unit_id"] for r in bundle["references"]}
        inline_units = [key for key in selected if key not in referenced] if reviewed else []
        if inline_units:
            choices.append((None, inline_units))
        for j, (reference, owner_units) in enumerate(choices):
            owner = create_model(f"Form{i}Owner{j}", __base__=address,
                                 unit_id=(Literal[tuple(owner_units)], ...))
            variants.append(create_model(f"SelectedFormUse{i}_{j}", __config__=config, **fields,
                reference_id=(Literal[reference], ...), owner=(owner, ...)))
    return reduce(or_, variants) if variants else FormUse


def owned_form_schemas(bundle, unit_ids, source_type):
    """Forms nested inside a duty need no model-generated owner or field addresses."""
    selected = form_use_schema(bundle, unit_ids, source_type)
    by_unit = defaultdict(list)
    if selected is FormUse:
        return by_unit
    for i, variant in enumerate(get_args(selected) or (selected,)):
        owner = variant.model_fields["owner"].annotation
        owner_units = get_args(owner.model_fields["unit_id"].annotation)
        binding = get_args(variant.model_fields["fields"].annotation)[0]
        fields_without_addresses = [create_model(f"OwnedForm{i}Field{j}",
            __config__=ConfigDict(extra="forbid"), **{
                key: (value.annotation, value) for key, value in item.model_fields.items()
                if key != "requirement"})
            for j, item in enumerate(get_args(binding) or (binding,))]
        field = reduce(or_, fields_without_addresses)
        groups = variant.model_fields["group_owners"].annotation
        selections = create_model(f"OwnedForm{i}Groups", __config__=ConfigDict(extra="forbid"),
            **{key: (bool, Field(description="Include this original group in this duty's form."))
               for key in groups.model_fields})
        fields = variant.model_fields["fields"]
        form = create_model(f"OwnedForm{i}", __config__=ConfigDict(extra="forbid"),
            document_id=(variant.model_fields["document_id"].annotation, ...),
            reference_id=(variant.model_fields["reference_id"].annotation, ...),
            group_selections=(selections, ...), fields=(list[field], fields))
        for uid in owner_units:
            by_unit[uid].append(form)
    return by_unit


def owned_form_use(form, unit_id, requirement_index):
    """Project structural containment to canonical addresses, without inferring duties."""
    address = {"unit_id": unit_id, "requirement_index": requirement_index}
    return {"document_id": form["document_id"], "reference_id": form["reference_id"],
            "owner": address,
            "group_owners": {key: address if include else None
                             for key, include in form["group_selections"].items()},
            "fields": [{**field, "requirement": address} for field in form["fields"]]}


def assign_form_fields(uses, bundle, addresses):
    """Expand allocations, never infer a duty, owner, condition or form applicability."""
    def duty(address):
        key = duty_address_key(address)
        if key not in addresses:
            raise ModelStageError("procedure", "invalid_form_duty", {"address": address})
        return addresses[key]

    for use in uses:
        owner = duty(use["owner"])
        # The application duty and the clause specifying its form can be different
        # originals. Declaring the reference also declares this source dependency.
        reference = next((r for r in bundle['references'] if r['id'] == use['reference_id']), None)
        if reference:
            owner['unit_ids'] = list(dict.fromkeys([*owner['unit_ids'], reference['unit_id']]))
        groups = bundle.get("reviewed_forms", {}).get(use["document_id"], {}).get("groups", {})
        for gid, address in use["group_owners"].items():
            if address is not None:
                target = duty(address)
                if reference:
                    target['unit_ids'] = list(dict.fromkeys([
                        *target['unit_ids'], reference['unit_id'],
                    ]))
                target["fields"].append(groups[gid])
                target["form_group_ids"].append(gid)
        for binding in use["fields"]:
            target = duty(binding['requirement'])
            if reference:
                target['unit_ids'] = list(dict.fromkeys([
                    *target['unit_ids'], reference['unit_id'],
                ]))
            target["fields"].append(
                {k: v for k, v in binding.items() if k != "requirement"},
            )


def compile_form_uses(uses, addresses):
    def rid(address):
        return addresses[duty_address_key(address)]["id"]

    return [{"document_id": use["document_id"], "reference_id": use["reference_id"],
             "owner_requirement_id": rid(use["owner"]),
             "group_owners": {gid: rid(address) if address is not None else None
                              for gid, address in use["group_owners"].items()},
             "fields": [{"requirement_id": rid(f["requirement"]),
                         **{k: v for k, v in f.items() if k != "requirement"}}
                        for f in use["fields"]]} for use in uses]


def duty_address_key(address):
    if isinstance(address, str):
        return address
    if "added" in address:
        return ("added", address["added"])
    return (address["unit_id"], address["requirement_index"])


def validate_form_uses(plan, bundle):
    """Enforce document/reference provenance, ownership and one allocation per use."""
    requirements = {r["id"]: r for r in plan["requirements"]}
    units = {u["id"]: u for u in bundle["units"]}
    documents = {d["document_id"] for d in bundle["documents"]}
    references = {r["id"]: r for r in bundle["references"]}
    decisions = {r["reference_id"]: r["applicability"] for r in plan["references"]}
    expected, selected = defaultdict(list), defaultdict(list)
    uses, identities = [], set()
    for use in plan["form_uses"]:
        did, ref_id = use["document_id"], use["reference_id"]
        related = form_requirement_ids(use)
        if did not in documents or not related <= requirements.keys():
            raise ModelStageError("procedure", "invalid_form_duty")
        owner = requirements[use["owner_requirement_id"]]
        reviewed = bundle.get("reviewed_forms", {}).get(did)
        if (reviewed and reviewed['decisions']['kind'] != 'form'
                or ref_id is None and not reviewed):
            raise ModelStageError("procedure", "unverified_inline_form", {"document_id": did})
        basis = owner["governing_unit_id"]
        clause_refs = [r for r in references.values() if r["unit_id"] == basis]
        if ref_id is not None:
            ref = references.get(ref_id)
            if (not ref or ref["unit_id"] not in owner['unit_ids']
                    or did not in ref["candidate_document_ids"]
                    or ref["identity_status"] != "candidate"
                    or decisions.get(ref_id) != "required"):
                raise ModelStageError("procedure", "form_reference_mismatch", {
                    "document_id": did, "reference_id": ref_id, "governing_unit_id": basis,
                })
            basis = ref['unit_id']
        elif clause_refs:
            # Null cannot bypass a parsed reference to a different form.
            raise ModelStageError("procedure", "form_reference_required", {
                "document_id": did, "governing_unit_id": basis,
            })
        elif units[basis]["document_id"] != did:
            raise ModelStageError("procedure", "unanchored_form_use")
        # Multiple source-established branches may use one form. Repeating an entire
        # use for the same clause and condition is not a new branch or a signing step.
        identity = value_hash([did, basis, ref_id, owner["condition_kind"], owner["condition"],
                               owner["condition_evidence"]])
        if identity in identities:
            raise ModelStageError("procedure", "duplicate_form_use")
        identities.add(identity)
        reviewed = bundle.get("reviewed_forms", {}).get(did)
        groups = reviewed["groups"] if reviewed else {}
        if (not set(use["group_owners"]) <= groups.keys() or reviewed and use["fields"]):
            raise ModelStageError("procedure", "invalid_form_allocation")
        # Missing keys can only be from a local repair whose scope excluded those
        # originals; complete canonical state must still account for every group.
        if set(use["group_owners"]) != set(groups):
            raise ModelStageError("procedure", "incomplete_form_allocation")
        allocations = []
        for gid, rid in use["group_owners"].items():
            if rid is not None:
                allocations.append((rid, groups[gid]))
                selected[rid].append(gid)
        allocations.extend((f["requirement_id"], {k: v for k, v in f.items()
                                                 if k != "requirement_id"}) for f in use["fields"])
        seen_fields = set()
        for rid, binding in allocations:
            target = requirements[rid]
            if (basis not in target["unit_ids"]
                    or target["condition_kind"] != owner["condition_kind"]
                    or target["condition"] != owner["condition"]
                    or target["condition_evidence"] != owner["condition_evidence"]):
                raise ModelStageError("procedure", "form_duty_scope_mismatch", {
                    "owner_requirement_id": owner["id"], "requirement_id": rid,
                })
            sources = [binding["unit_id"]]
            if binding["role"]:
                sources.append(binding["role"]["unit_id"])
            if any(uid not in units or units[uid]["document_id"] != did for uid in sources):
                raise ModelStageError("procedure", "form_document_mismatch")
            # Same original field cannot be assigned twice within a single use, even
            # when two duties have different IDs. Distinct conditional uses stay separate.
            labels = binding["labels"] or [None]
            for label in labels:
                key = value_hash([binding["unit_id"], binding["role"], label])
                if key in seen_fields:
                    raise ModelStageError("procedure", "duplicate_form_field_owner")
                seen_fields.add(key)
            expected[rid].append(binding)
        if not allocations:
            raise ModelStageError("procedure", "empty_form_use")
        uses.append({**use, "id": "fu_" + value_hash(use)[:16]})
    for rid, requirement in requirements.items():
        if (Counter(value_hash(f) for f in requirement["fields"])
                != Counter(value_hash(f) for f in expected[rid])
                or Counter(requirement["form_group_ids"]) != Counter(selected[rid])):
            raise ModelStageError("procedure", "form_allocation_changed", {"requirement_id": rid})
    return uses
