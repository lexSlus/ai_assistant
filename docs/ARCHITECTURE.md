# Architecture

```mermaid
flowchart TD
    Client["Tauri + React"] --> Gateway["Nginx"] --> API["FastAPI / Uvicorn"]
    API --> Flow["LangChain create_agent / LangGraph"]
    Flow --> Search["Qdrant hybrid retrieval + local reranking"]
    Flow --> Tools["MCP Toolbox: prepared read-only SQL"]
    Flow <--> Model["Configured chat model provider"]
    Flow --> Review["Structured answer review"]
    Review --> Delivery["Citation validation and optional export"]
    Delivery --> API
    Tools --> PG[("PostgreSQL")]
    API <--> PG
    API <--> Files[("SeaweedFS: local S3 API")]
    API --> Queue["Redis / Celery"] --> Ingest["Docling ingestion"]
    Ingest --> PG
    Ingest --> Search
```

## Request processing

`api.py` wires dependencies and routes. `turns.py` handles request identity, per-conversation
locking, accepted history, publication binding and delivery. `rag_context.py` searches the
original query, resolves the task using conversation context, and prepares evidence.
`agent.py` assembles the standard agent loop with application middleware. The agent can read
sources and table values through `document_tools.py` and `ops/toolbox.yaml`.

`answer_review.py` checks drafts. `citations.py` binds admitted source identifiers to the
current publication. `artifacts.py` creates DOCX/XLSX exports after content review. SSE sends
progress and the final result rather than exposing an unverified draft token by token.

## Storage and ingestion

PostgreSQL stores visible chat history, graph checkpoints, preferences, immutable document
revisions, text chunks, tables and publication metadata. Qdrant stores the hybrid search
representation. SeaweedFS stores original and generated file bytes. Celery/Redis execute
document ingestion jobs. Docling provides extraction and chunking; the application supplies
provenance and publication rules.

The standard search implementation uses BGE-M3 dense embeddings, BM25 sparse retrieval and a
BGE cross-encoder reranker. The configured retrieval step selects 5 of 20 candidates. Exact
table tools operate on PostgreSQL values rather than relying on model arithmetic.

## Boundaries and experimental code

Frameworks own the agent loop, graph execution, persistence adapters and model integrations.
Application code owns schemas, task interpretation, evidence selection, admission rules,
request coordination and the criteria used by the reviewer. Correct schema and source IDs
cannot by themselves establish answer completeness or the right comparison scope.

The source includes focused, compound, hierarchical and prepared-procedure experiments.
Their settings are disabled in the example configuration. A source file's presence does not
mean that its workflow is enabled or that it passed semantic acceptance. Health, source build
identity and the effective configuration should be checked separately when deploying.
