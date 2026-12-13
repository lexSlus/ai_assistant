"""Resolve source IDs into the existing client contract without rewriting the answer."""

import hashlib
import json
from urllib.parse import quote

from goavisa.schemas import REFERENCE, ChatResponse, Citation


class CitationError(ValueError):
    pass


async def present_reply(app, reply, result, request, conversation_id):
    settings = app.state.settings
    used = list(dict.fromkeys(REFERENCE.findall(reply.answer)))
    if set(used) != set(reply.source_ids):
        raise CitationError("citation_list_mismatch")
    if any(
        result.get("seen_sources", {}).get(source) != str(request.request_id) for source in used
    ):
        raise CitationError("citation_not_read_this_turn")
    citations = []
    async with app.state.pool.connection() as conn:
        for index, source_id in enumerate(used, 1):
            is_file = source_id.startswith("file:")
            record = await (
                await conn.execute(
                    "SELECT d.id AS document_id,d.source,r.id AS revision_id,r.sha256,"
                    "c.text,c.item_refs,anchor.table_id,anchor.row_index,t.headers "
                    "FROM source_revisions r JOIN source_documents d "
                    "ON d.id=r.document_id LEFT JOIN source_chunks c ON c.revision_id=r.id "
                    "AND c.id=%s LEFT JOIN source_table_rows anchor ON anchor.source_id=c.id "
                    "LEFT JOIN source_tables t ON t.id=anchor.table_id "
                    "JOIN corpus_members m ON m.revision_id=r.id "
                    "JOIN app_requests a ON a.publication_id=m.publication_id "
                    "WHERE d.user_id=%s AND a.user_id=%s AND a.request_id=%s "
                    "AND (c.id=%s OR (%s AND r.id::text=%s)) LIMIT 1",
                    (
                        source_id,
                        settings.local_user_id,
                        settings.local_user_id,
                        request.request_id,
                        source_id,
                        is_file,
                        source_id.removeprefix("file:"),
                    ),
                )
            ).fetchone()
            if not record:
                raise CitationError("citation_outside_request_corpus")
            text = record["source"] if is_file else record["text"]
            if not is_file and record["table_id"]:
                # A raw subtotal row may not name its group. Keep a bounded source
                # window, just as retrieval does, without inferring a parent or a sum.
                neighbors = await (
                    await conn.execute(
                        "SELECT row_index,cells FROM source_table_rows WHERE table_id=%s "
                        "AND row_index BETWEEN %s AND %s ORDER BY row_index",
                        (
                            record["table_id"],
                            max(0, record["row_index"] - 12),
                            record["row_index"] - 1,
                        ),
                    )
                ).fetchall()
                text = json.dumps(
                    {
                        "selected_row": json.loads(text),
                        "column_context": record["headers"],
                        "preceding_rows": neighbors,
                    },
                    ensure_ascii=False,
                )
            file_url = (
                f"/storage/docs/{record['revision_id']}/"
                f"{quote(record['source'].rsplit('/', 1)[-1])}"
                f"?sha256={record['sha256']}&canonical_doc_id={record['document_id']}"
            )
            citations.append(
                Citation(
                    index=index,
                    text=text,
                    source=record["source"],
                    file_url=file_url,
                    canonical_doc_id=str(record["document_id"]),
                    source_sha256=record["sha256"],
                    locator_type="file" if is_file else "docling_item",
                    locator_value=record["revision_id"].hex
                    if is_file
                    else ",".join(record["item_refs"]),
                    excerpt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                )
            )
    numbers = {source: index for index, source in enumerate(used, 1)}
    answer = REFERENCE.sub(lambda match: f"[{numbers[match.group(1)]}]", reply.answer)
    return ChatResponse(
        answer=answer,
        citations=citations,
        sources=list(dict.fromkeys(c.source for c in citations)),
        conversation_id=str(conversation_id),
        request_id=str(request.request_id),
        client_turn_sequence=request.client_turn_sequence,
        status=reply.status,
        document_choices=reply.document_choices,
    )
