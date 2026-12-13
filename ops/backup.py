"""Standard pg_dump snapshot + Qdrant snapshots + exact S3 object versions."""

import json
import subprocess
from contextlib import closing
from datetime import UTC, datetime

import httpx
import psycopg
from psycopg.rows import dict_row
from qdrant_client import QdrantClient

from goavisa.files import read_original
from goavisa.settings import ROOT, get_settings


def main():
    settings = get_settings()
    destination = ROOT / "storage/backups" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination.mkdir(parents=True)
    report = {"created_at": datetime.now(UTC).isoformat(), "collections": [], "objects": []}
    with psycopg.connect(settings.database_url.get_secret_value(), row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot = conn.execute("SELECT pg_export_snapshot() AS id").fetchone()["id"]
        with (destination / "postgres.dump").open("wb") as output:
            subprocess.run(
                [
                    "docker",
                    "compose",
                    "exec",
                    "-T",
                    "postgres",
                    "pg_dump",
                    "-U",
                    "goavisa",
                    "-d",
                    "goavisa",
                    "-Fc",
                    "--no-owner",
                    "--no-acl",
                    "--snapshot",
                    snapshot,
                ],
                cwd=ROOT,
                stdout=output,
                check=True,
            )
        objects = conn.execute(
            "SELECT DISTINCT object_key,object_version,sha256,media_type FROM source_revisions"
        ).fetchall()
        collections = conn.execute(
            "SELECT collection FROM corpus_publications WHERE state='ready'"
        ).fetchall()
        report["counts"] = {
            table: conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]
            for table in ("app_conversations", "app_messages", "checkpoints", "source_revisions")
        }
    (destination / "objects").mkdir()
    for obj in objects:
        data = read_original(
            settings, key=obj["object_key"], version=obj["object_version"], sha256=obj["sha256"]
        )
        (destination / "objects" / obj["sha256"]).write_bytes(data)
        report["objects"].append(obj)
    with closing(QdrantClient(settings.qdrant_url, timeout=120)) as client:
        for entry in collections:
            collection = entry["collection"]
            snapshot = client.create_snapshot(collection)
            response = httpx.get(
                f"{settings.qdrant_url}/collections/{collection}/snapshots/{snapshot.name}",
                timeout=120,
            )
            response.raise_for_status()
            name = collection + ".snapshot"
            (destination / name).write_bytes(response.content)
            report["collections"].append(
                {
                    "name": collection,
                    "file": name,
                    "count": client.count(collection, exact=True).count,
                }
            )
    (destination / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(str(destination), flush=True)
    print(
        json.dumps(
            {"objects": len(objects), "collections": len(collections), "counts": report["counts"]}
        )
    )


if __name__ == "__main__":
    main()
