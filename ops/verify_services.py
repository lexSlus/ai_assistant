"""Read-only service checks; never calls the paid model provider."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import psycopg
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from qdrant_client import QdrantClient

from goavisa.files import s3_client
from goavisa.settings import ROOT, get_settings

settings = get_settings()
report = {}
with psycopg.connect(settings.database_url.get_secret_value(), row_factory=dict_row) as conn:
    publication = conn.execute(
        "SELECT id,collection FROM corpus_publications WHERE active AND user_id=%s",
        (settings.local_user_id,),
    ).fetchone()
    report["publication_id"] = str(publication["id"])
    report["published_documents"] = conn.execute(
        "SELECT count(*) AS n FROM corpus_members WHERE publication_id=%s",
        (publication["id"],),
    ).fetchone()["n"]
    report["search_chunks"] = conn.execute(
        "SELECT count(*) AS n FROM source_chunks c JOIN corpus_members m "
        "ON m.revision_id=c.revision_id WHERE m.publication_id=%s AND c.kind='text'",
        (publication["id"],),
    ).fetchone()["n"]
with PostgresStore.from_conn_string(settings.database_url.get_secret_value()) as store:
    preferences = store.search((str(settings.local_user_id), "preferences"))
    report["remaining_preference_count"] = len(preferences)
client = QdrantClient(settings.qdrant_url)
report["indexed_points"] = client.count(publication["collection"], exact=True).count
client.close()
report["s3_versioning"] = s3_client(settings).get_bucket_versioning(Bucket=settings.s3_bucket)[
    "Status"
]
if settings.langfuse_enabled:
    now = datetime.now(UTC)
    response = httpx.get(
        settings.langfuse_url + "/api/public/v2/observations",
        auth=(settings.langfuse_public_key, settings.langfuse_secret_key.get_secret_value()),
        params={
            "fromStartTime": (now - timedelta(hours=3)).isoformat(),
            "toStartTime": now.isoformat(),
            "limit": 100,
            "fields": "core,basic,usage,trace_context",
        },
        timeout=30,
    )
    response.raise_for_status()
    observations = response.json()["data"]
    report["tracing"] = {
        "observations_in_sample": len(observations),
        "types": sorted({o.get("type", "") for o in observations}),
        "session_linked": sum(
            bool(o.get("sessionId") or o.get("trace", {}).get("sessionId")) for o in observations
        ),
        "generation_usage_present": any(
            o.get("usageDetails") for o in observations if o.get("type") == "GENERATION"
        ),
    }
(ROOT / "storage/services-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
