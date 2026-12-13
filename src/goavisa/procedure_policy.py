"""Shared applicability policy and source witnesses, not a topic-specific decision tree."""

from typing import Literal

from pydantic import BaseModel

from goavisa.task_context import contains_quote

APPLICABILITY_RULES = """The task is to EXPLAIN how the requested process works, not to
decide an individual's eligibility or assert that an action has already happened.
Explain the common path and source-established conditional branches of THAT process.
An unstated personal fact or subtype is NOT evidence that a branch is false. Keep its
condition explicit instead of assuming a default subtype or dropping the branch.
An 'if' branch in an explanation does not require the user to confirm that its condition
holds. Preserve exceptions/extra duties when the sources establish them. Do not import
separate processes with another outcome (e.g. subsequent maintenance into acquisition).
Explicit user constraints must be verified. Original definitions can also establish which
category the requested subject belongs to: use that positive source evidence when excluding
a mutually exclusive branch. Do not infer category membership from a familiar name alone.
Category definitions may require several attributes or specifications together. A shared
noun establishes none of the unstated qualifying attributes. Before excluding a branch,
verify ALL defining qualifiers from the actual request or original evidence. When the
request leaves them unspecified, explain the source-established branches conditionally;
do not narrow the request to one catalogue entry or one specification by default.
Resolver suggestions and earlier model answers do not establish constraints or source duties.
Structural units are evidence boundaries, not one independent obligation per paragraph.
Read an introductory clause together with the actions it introduces. If its subject, purpose
and mandatory force are already preserved in those actions, the introduction is context;
do not add or demand a separate instruction merely to repeat that the actions are required.
Any additional actor, restriction or condition in the introduction must still be preserved.
A definition or classification that selects a procedural branch normally belongs in that
branch's condition/explanation, with its original unit bound as support. Do not turn it into
another action or prerequisite unless the source actually imposes a separate duty. A unit
may provide context to a duty owned by another unit. Headings can impose real duties too:
decide from their substantive content, never solely from typography or document labels.
The scope of a condition is its own duty: an additional justification conditioned on a
variant does not automatically make a referenced base application conditional on that
variant. Read the whole clause, form purpose and governing context. Split duties with
different conditions; forms inherit the condition of the duty requiring that form.
Use unconditional for ordinary steps in the process, including completion/recording;
encode their order in the action. Use conditional for an actual source-stated trigger,
with original evidence establishing it. Unknown user circumstances are not an unknown
source condition. Do not assert that an unverified condition has occurred.
A source gap must identify an unresolved rule or required dependency that prevents an
answer to the requested process, anchored to exact original text. Unasked quantities,
unspecified names, actors, deadlines or approval routes are not missing obligations.
Do not demand an entitlement calculation for a request asking for a process. If a fact
is unspecified, do not invent it; that alone does not make the whole explanation partial.
Form fields explicitly belong to the requirement declaring them and inherit its condition.
Their role witness identifies whose fields they are; it need not be the actor filling them.
Preserve every original label/qualifier. Labels under a person's blank specify that person's
fields; do not transfer them to another actor. Document-author signatures and approval metadata
do not become applicant fields. Explain fields without reproducing template blank lines.
"""


class SourceWitness(BaseModel):
    unit_id: str
    quote: str


class SourceGap(BaseModel):
    kind: Literal["missing_required_reference", "ambiguous_source_rule"]
    unit_ids: list[str]
    evidence: list[SourceWitness]
    detail: str


def valid_source_witnesses(witnesses, units, allowed=None):
    return bool(witnesses) and all(
        w["unit_id"] in units
        and (allowed is None or w["unit_id"] in allowed)
        and contains_quote(units[w["unit_id"]]["text"], w["quote"])
        for w in witnesses
    )


def verified_constraint_quotes(bundle):
    task = bundle.get("resolved_task", {})
    return {entry["quote"] for values in task.get("constraint_evidence", {}).values()
            for entry in values}


def source_review_history(history, bundle):
    """Compact, fallible feedback bound to the current originals, not copied source text."""
    # The latest completed audit supersedes earlier feedback for both preparation
    # repair and review. Full historical judgments remain in the graph checkpoint.
    history = [review for review in history if review.get("status") == "completed"][-1:]
    units = {u["id"] for u in bundle["units"]}
    result = {}
    for i, review in enumerate(history):
        previous = {r["id"]: r for r in review.get("reviewed_requirements", [])}
        for j, defect in enumerate(review.get("preparation_defects", [])):
            if not defect.get("unit_ids") or not set(defect["unit_ids"]) <= units:
                continue
            result[f"review{i}_defect{j}"] = {
                **{k: v for k, v in defect.items() if k != "evidence"},
                "previous_requirements": [previous[rid] for rid in defect["requirement_ids"]
                                          if rid in previous],
            }
    return result
