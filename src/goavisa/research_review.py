"""Use the existing line-coverage reviewer for a prepared, bounded procedure."""

import json

from goavisa.focused_review import original_sources
from goavisa.procedure_review import procedure_evaluator
from goavisa.response_schema import PhaseAwareJudge


def procedure_payload(kwargs):
    inputs, evidence = json.loads(kwargs["inputs"]), json.loads(kwargs["context"])
    contract = inputs.get("research_scope") or {}
    primary = set(contract.get("primary_document_ids", []))
    if (not inputs.get("research") or not primary
            or inputs.get("review_kind") == "export_content"
            or inputs.get("resolved_task", {}).get("content_kind") != "instruction"):
        return None
    originals = original_sources(evidence)
    cited = {sid for block in inputs["answer_blocks"] for sid in block.get("source_ids", [])}
    # Primary originals set completeness obligations. Other originals are included when
    # needed to check the actual claims; unrelated discovery does not create obligations.
    sources = [s for s in originals if s.get("document_id") in primary or s["source_id"] in cited]
    sources.sort(key=lambda s: (s.get("document_id", ""), s.get("sequence", 0)))
    catalog = [row for item in evidence if item.get("tool") == "initial_retrieval"
               for row in item.get("result", {}).get("available_files", [])]
    inputs["task_contract"] = {
        "scope": "full_procedures", "research_scope": contract,
        "full_procedures": [op.get("request") for op in contract.get("operations", [])],
        "original_question": inputs.get("user_requests", [])[-1:],
    }
    context = {"sources": sources, "available_files": catalog,
               "read_sources": [{k: v for k, v in s.items() if k != "text"} for s in originals]}
    return {**kwargs, "inputs": json.dumps(inputs, ensure_ascii=False),
            "context": json.dumps(context, ensure_ascii=False)}


def research_evaluator(model, fallback):
    async def evaluate(**kwargs):
        payload = procedure_payload(kwargs)
        if payload is None:
            return await fallback(**kwargs)
        # Its cancellation event and window work belong to this review attempt, never
        # to all requests sharing a cached agent instance.
        evaluator = procedure_evaluator(PhaseAwareJudge(delegate=model), compact=True, keyed=True)
        return await evaluator(**payload)

    return evaluate
