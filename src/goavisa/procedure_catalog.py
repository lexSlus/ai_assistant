"""Revision-bound Docling structure for procedure source selection.

Docling owns reading order, table cells and item identity. This adapter resolves ordinary
numbered appendix mentions inside an authorized document family; it does not infer duties.
Ambiguous candidates remain explicit and are never resolved by a bare appendix number.
"""

import re
from pathlib import PurePosixPath

import psycopg
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer
from docling_core.types.doc import DoclingDocument, InlineGroup, TableItem, TextItem
from psycopg.rows import dict_row

APPENDIX = re.compile(
    r"\b(?:додат(?:ок|к(?:а|у|ом|и|ів|ах|ами))|приложени(?:е|я|ю|ем|и|й|ях)|"
    r"annex(?:es)?|appendi(?:x|ces))\s*(?:№\s*)?(\d+)", re.IGNORECASE,
)


def family(path):
    return str(PurePosixPath(path.replace("\\", "/")).parent).casefold()


class ProcedureCatalog:
    def __init__(self, rows=()):
        self.documents = {}
        for row in rows:
            doc = DoclingDocument.model_validate(row["docling_json"])
            content = []
            table_depth = None
            serializer = ChunkingDocSerializer(doc=doc)
            visited = set()
            for item, depth in doc.iterate_items():
                if item.self_ref in visited:
                    continue
                if table_depth is not None and depth > table_depth:
                    continue  # Table cells already occur in grid; do not emit child text twice.
                table_depth = None
                if isinstance(item, TableItem):
                    table_depth = depth
                    content.append({"item_ref": item.self_ref, "type": "table",
                                    "cells": [[cell.text for cell in line]
                                              for line in item.data.grid],
                                    "column_headers": [{
                                        "label": cell.text,
                                        "start_row": cell.start_row_offset_idx,
                                        "end_row": cell.end_row_offset_idx,
                                        "start_col": cell.start_col_offset_idx,
                                        "end_col": cell.end_col_offset_idx,
                                    } for cell in item.data.table_cells
                                        if cell.column_header and cell.text.strip()]})
                elif isinstance(item, TextItem):
                    text = item.text
                    # Docling represents rich inline paragraphs as an empty TextItem
                    # with an InlineGroup child. Its chunk metadata names the parent.
                    # Use the same serializer as chunking and consume its visited refs,
                    # preserving one complete clause instead of orphan text/link pieces.
                    if (not text and len(item.children) == 1
                            and isinstance(item.children[0].resolve(doc), InlineGroup)):
                        text = serializer.serialize(item=item, visited=visited).text
                    if not text.strip():
                        continue
                    content.append({"item_ref": item.self_ref, "type": "text",
                                    "text": text, "label": str(item.label.value),
                                    "marker": getattr(item, "marker", "")})
            first_text = next((v["text"] for v in content if v["type"] == "text"), "")
            appendix = APPENDIX.match(first_text.strip())
            self.documents[row["source"]] = {
                "source": row["source"], "content": content,
                "document_id": str(row.get("document_id", "")),
                "revision_id": str(row.get("revision_id", "")),
                "appendix_number": int(appendix[1]) if appendix else None,
                "has_tables": any(v["type"] == "table" for v in content),
                # Discovery metadata only. The model must read the authorized originals
                # before using a title/header as evidence for a procedural assertion.
                "header": "\n".join(v["text"] for v in content[:10] if v["type"] == "text"),
            }

    @classmethod
    async def load(cls, settings, retrieval):
        ids = [r["document_id"] for r in retrieval.get("catalog_window", [])]
        if not ids:
            return cls()
        async with await psycopg.AsyncConnection.connect(
            settings.database_url.get_secret_value(), row_factory=dict_row,
        ) as conn:
            cursor = await conn.execute(
                "SELECT d.source,d.id AS document_id,r.id AS revision_id,r.docling_json "
                "FROM corpus_publications p "
                "JOIN corpus_members m ON m.publication_id=p.id "
                "JOIN source_revisions r ON r.id=m.revision_id "
                "JOIN source_documents d ON d.id=r.document_id "
                "WHERE p.id=%s AND p.state='ready' AND p.user_id=%s AND d.user_id=%s "
                "AND d.id=ANY(%s::uuid[])",
                (retrieval["publication_id"], settings.local_user_id, settings.local_user_id, ids),
            )
            return cls(await cursor.fetchall())

    def descriptors(self, paths):
        entries = []
        for path in paths:
            doc = self.documents.get(path, {})
            header = doc.get("header", "")
            entries.append({"source": path,
                            **{k: v for k, v in doc.items()
                               if k in {"appendix_number", "has_tables"}},
                            "header_excerpt": header[:600],
                            "header_truncated": len(header) > 600})
        return entries

    def selection_documents(self, documents):
        return [{"source": doc["source"], "complete": doc["complete"],
                 **({"content": self.documents[doc["source"]]["content"]}
                    if doc["complete"] and doc["source"] in self.documents
                    else {"text": doc["text"]})} for doc in documents]

    def reference_links(self, sources, available_files):
        """Bind each mention to its original clause and same-family, declared candidates.

        Unknown formats and cross-family references are left to the existing reader/model.
        File names alone are not evidence of ownership. The original appendix heading and
        parent clause remain in the selection payload for the applicability decision.
        """
        links, seen = [], set()
        for row in sources:
            path = row["source"]
            if self.documents.get(path, {}).get("appendix_number") is not None:
                continue  # A form's own title is not a dependency on another form.
            for line, text in enumerate(row["text"].split("\n")):
                for mention in APPENDIX.finditer(text):
                    number = int(mention[1])
                    key = (path, number, text.strip())
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates = [target for target in available_files if target != path
                                  and family(target) == family(path)
                                  and self.documents.get(target, {}).get("appendix_number")
                                  == number]
                    if candidates:
                        links.append({"source_id": row["source_id"], "source": path,
                                      "line": line, "clause": text, "number": number,
                                      "candidates": candidates})
        return links

    def can_defer_table(self, path):
        doc = self.documents.get(path, {})
        # A mixed form must not disappear just because it contains a table. No manifest
        # or no declared structure means retaining the original, not guessing its type.
        return doc.get("has_tables", False) and doc.get("appendix_number") is None
