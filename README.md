# GoAvisa Assistant

Document chat assistant with a Python backend and a Tauri desktop client. The backend uses
FastAPI, LangChain/LangGraph, PostgreSQL, Qdrant, Docling and MCP Toolbox. This is a source
snapshot prepared on 2026-12-13, including experimental modules that are disabled by default.
It does not assert that all quality checks or experimental workflows have passed acceptance.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/goavisa/` | API, agent, retrieval, document processing, review and persistence |
| `frontend/` | React/TypeScript UI, Tauri Rust application and required assets |
| `migrations/` | PostgreSQL schema migrations |
| `ops/` | Service management, ingestion, read-only role setup and backup helpers |
| `tests/` | Technical checks with fake model responses; some require local services |
| `docs/` | Architecture and learning material |

Private documents, conversations, provider traces, acceptance reports, database dumps, model
caches, machine-specific settings and compiled installers are not part of this repository.
The deployed environment is separate from this source snapshot.

## Backend setup on Windows

Prerequisites: Python 3.11 or 3.12, uv and Docker Desktop. Install the pinned dependencies:

```powershell
uv sync --locked --extra documents --extra ui-tests
Copy-Item .env.example .env
New-Item -ItemType Directory -Force storage, data/documents
```

Configure `.env` locally before starting services. Supply your provider key, a new UUID for
`GOAVISA_LOCAL_USER_ID`, a strong database password and the matching `GOAVISA_DATABASE_URL`,
and new values for `GOAVISA_S3_ACCESS_KEY`, `GOAVISA_S3_SECRET_KEY` and
`GOAVISA_READER_PASSWORD`. Never commit `.env`. The example `change-me` password is a placeholder.

Initial provisioning uses the existing helpers, in this order:

```powershell
docker compose -f compose.yaml up -d --wait postgres redis files qdrant
uv run --no-sync python -m alembic upgrade head
uv run --no-sync python ops/configure_reader.py
uv run --no-sync python -c "from goavisa.files import initialize_bucket; from goavisa.settings import get_settings; initialize_bucket(get_settings())"
uv run --no-sync python ops/configure_observability.py
uv run --no-sync python ops/manage.py start
```

`configure_observability.py` generates local Langfuse credentials and creates its database
and bucket. `manage.py` starts the Compose infrastructure including Langfuse, then hidden
API and Celery processes. Set `GOAVISA_LANGFUSE_ENABLED=true` to emit model traces. Its false
value disables application tracing; it does not remove the Langfuse Compose services.

API: `http://127.0.0.1:8004`; gateway in the example configuration: `http://127.0.0.1:8002`.
Use `uv run --no-sync python ops/manage.py status` to inspect the API. Before LAN access,
set the actual `GOAVISA_GATEWAY_LAN_IP`. The example address `192.0.2.10` is documentation only.
GPU reranking is optional: install `--extra cuda` and set `GOAVISA_RERANKER_DEVICE=cuda`
only on a compatible NVIDIA host; the template uses CPU.

Place your own DOCX files in `data/documents/` and run:

```powershell
uv run --no-sync python ops/ingest_corpus.py
```

Document processing uses local embedding/reranking weights. Initial setup may download
models and containers. The document API supports DOCX up to 20 MB. `ops/verify_services.py`
expects an existing publication; use it after initial ingestion.

## Desktop client

Install a supported Node.js version, Rust and the Tauri Windows build prerequisites.

```powershell
cd frontend
npm ci
Copy-Item .env.example .env
npm run build
```

For a LAN installer, copy `.env.lan.example` to `.env.lan`, enter your server's reachable
address and run `npm run release:lan`. Tauri's saved server address can override the built-in
default. The desktop installer includes the client, not the backend or document corpus.

## Verification and limitations

`npm test` in `frontend/` runs client checks. Backend checks are in `tests/`; read each test's
requirements before running against a database. Several use real PostgreSQL/Toolbox services
or an ingested corpus, even though model responses are fake. Use an isolated test environment.
No live model benchmark is run automatically by this repository.

The server currently uses one configured local owner. This is not a multi-user login system;
admin routes must not be assumed to provide separate administrator authentication. The
default deployment is for a controlled local network. Model/provider configuration and
support for tool calling and structured output must be verified when switching providers.

Checkpoint recovery, citation existence and valid JSON do not prove semantic correctness
or procedure completeness. Disabled experimental routes need their own acceptance tests.

Read [architecture](docs/ARCHITECTURE.md), the [learning plan](docs/ARCHITECTURE-LEARNING-PLAN.md)
and [lesson 1](docs/LESSON-01-SYSTEM-COMPONENTS.md). See [snapshot scope](docs/SNAPSHOT-SCOPE.md)
for what was intentionally omitted from the public source tree.
