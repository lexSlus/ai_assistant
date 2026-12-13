"""LangChain parent retrieval over the current turn's authorized Qdrant results.

The vector adapter reuses actual ranked hits; it neither embeds again nor changes rank.
The per-turn store contains original sections, never model-generated summaries. It is
not shared between users, publications or requests.
"""

import uuid
from collections import defaultdict

from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langchain_core.vectorstores import VectorStore


class RankedHits(VectorStore):
    """Read-only bridge from an already executed hybrid/reranked search to LangChain."""

    def __init__(self, queries):
        self.queries = queries

    def similarity_search(self, query, k=4, **kwargs):
        # Do not truncate a completed upstream search a second time.
        return list(self.queries.get(query, []))

    async def asimilarity_search(self, query, k=4, **kwargs):
        return self.similarity_search(query, k=k, **kwargs)

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, **kwargs):
        raise NotImplementedError("Read-only ranked results; indexing stays in Qdrant")


class SectionIndex:
    def __init__(self, retrieval):
        by_document = defaultdict(dict)
        for row in retrieval["matches"]:
            by_document[row["document_id"]][row["source_id"]] = row
        complete = {p["document_id"] for p in retrieval.get("parent_reads", []) if p["complete"]}
        self.sections = {}
        self.documents = {}
        source_parents = {}
        document_parents = {}
        for doc, sources in by_document.items():
            ordered = sorted(sources.values(), key=lambda r: r.get("sequence", 0))
            document_key = str(uuid.uuid5(uuid.NAMESPACE_URL,
                                          "document:" + ordered[0]["source_id"]))
            self.documents[document_key] = Document(
                id=document_key, page_content="\n\n".join(row["text"] for row in ordered),
                metadata={"document_id": doc, "source": ordered[0]["source"],
                          "sources": ordered, "complete": doc in complete},
            )
            document_parents.update((row["source_id"], document_key) for row in ordered)
            groups = []
            for row in ordered:
                headings = row.get("headings") or []
                heading = headings[0] if headings else ""
                if not groups or groups[-1][0] != heading:
                    groups.append((heading, []))
                groups[-1][1].append(row)
            for heading, rows in groups:
                # Original immutable excerpt IDs scope parents to their exact revision.
                key = str(uuid.uuid5(uuid.NAMESPACE_URL, "section:" + rows[0]["source_id"]))
                self.sections[key] = Document(
                    id=key, page_content="\n\n".join(row["text"] for row in rows),
                    metadata={
                        "section_id": key, "document_id": doc, "source": rows[0]["source"],
                        "title": heading or rows[0]["source"], "sources": rows,
                        "start_sequence": rows[0].get("sequence", 0),
                        "end_sequence": rows[-1].get("sequence", 0),
                        "complete": doc in complete,
                    },
                )
                source_parents.update((row["source_id"], key) for row in rows)
        self.retriever = self._retriever(
            retrieval["query_results"], source_parents, self.sections,
        )
        self.document_retriever = self._retriever(
            retrieval["query_results"], document_parents, self.documents,
        )

    @staticmethod
    def _retriever(results, parents, documents):
        hits = {result["query"]: [
            Document(page_content="", metadata={"parent_id": parents[sid]})
            for sid in result["source_ids"] if sid in parents
        ] for result in results}
        store = InMemoryStore()
        store.mset(list(documents.items()))
        return MultiVectorRetriever(
            vectorstore=RankedHits(hits), docstore=store, id_key="parent_id",
        )

    async def retrieve(self, query, *, whole_documents=False):
        retriever = self.document_retriever if whole_documents else self.retriever
        return await retriever.ainvoke(query)

    def catalog(self):
        return [{
            key: value for key, value in doc.metadata.items() if key != "sources"
        } for doc in self.sections.values()]

    def read(self, section_ids):
        if not set(section_ids) <= self.sections.keys():
            raise ValueError("Unknown section; use the current authorized section catalog")
        return list({row["source_id"]: row for sid in section_ids
                     for row in self.sections[sid].metadata["sources"]}.values())
