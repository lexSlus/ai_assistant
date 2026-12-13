"""Framework tools plus a thin adapter to the Qdrant integration."""

import asyncio

from langchain.tools import tool
from toolbox_core.protocol import Protocol
from toolbox_langchain import ToolboxClient

from goavisa.settings import Settings


def toolbox_client(settings: Settings):
    return ToolboxClient(settings.toolbox_url, protocol=Protocol.MCP_v20251125)


async def tools_for(settings, client, publication):
    publication_id = (
        str(publication["id"]) if publication else "00000000-0000-0000-0000-000000000000"
    )
    sql_tools = await asyncio.to_thread(
        client.load_toolset,
        bound_params={"owner_id": str(settings.local_user_id), "publication_id": publication_id},
    )

    @tool
    async def search_documents(query: str, document_id: str = "") -> dict:
        """Search internal document text semantically and lexically; return 5 reranked excerpts.

        Use the relation and subject in the question. document_id optionally narrows to an
        exact ID returned by catalog/search; empty searches the full published corpus.
        Ranking scores are relevance only. Use read_context/read_document for complete
        procedures, and inspect_tables plus exact-cell/ranking tools for numeric answers.
        Empty scoped results do not establish absence from the entire corpus.
        """
        if not publication:
            return {"status": "no_published_corpus", "matches": [], "count": 0}
        from goavisa.retrieval import search

        matches = await asyncio.to_thread(
            search, settings, publication["collection"], query, document_id
        )
        return {
            "status": "complete",
            "matches": matches,
            "count": len(matches),
            "scope": document_id or "published_corpus",
        }

    return [*sql_tools, search_documents]
