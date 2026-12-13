"""Restore a backup into NEW database, bucket and collections, then verify exact contents.

No working database/bucket/collection is overwritten or deleted.
"""

import argparse
import asyncio
import hashlib
import json
import re
import subprocess
import uuid
from contextlib import closing
from pathlib import Path

import httpx
import psycopg
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row
from pydantic import SecretStr
from qdrant_client import QdrantClient

from goavisa.api import create_app
from goavisa.files import initialize_bucket, read_original, s3_client, save_original
from goavisa.settings import ROOT, get_settings


def cleanup_copy(settings, report):
    """Remove only the disposable namespace produced by this restore check."""
    database, bucket, prefix = report["database"], report["bucket"], report["collections_prefix"]
    match = re.fullmatch(r"goavisa_restore_([0-9a-f]{10})", database)
    if not match:
        raise ValueError("not_a_restore_check_database")
    suffix = match.group(1)
    if bucket != f"goavisa-restore-{suffix}" or prefix != f"restore_{suffix}_":
        raise ValueError("restore_namespace_mismatch")
    if database == conninfo_to_dict(settings.database_url.get_secret_value()).get("dbname"):
        raise ValueError("cannot_remove_working_database")
    if bucket == settings.s3_bucket:
        raise ValueError("cannot_remove_working_bucket")
    with psycopg.connect(settings.database_url.get_secret_value(), autocommit=True) as conn:
        working = {r[0] for r in conn.execute("SELECT collection FROM corpus_publications")}
        with closing(QdrantClient(settings.qdrant_url)) as client:
            names = [
                c.name for c in client.get_collections().collections if c.name.startswith(prefix)
            ]
            if set(names) & working:
                raise ValueError("cannot_remove_working_collection")
            for name in names:
                client.delete_collection(name)
        storage = s3_client(settings)
        for page in storage.get_paginator("list_object_versions").paginate(Bucket=bucket):
            objects = [
                {"Key": v["Key"], "VersionId": v["VersionId"]}
                for key in ("Versions", "DeleteMarkers")
                for v in page.get(key, [])
            ]
            if objects:
                result = storage.delete_objects(Bucket=bucket, Delete={"Objects": objects})
                if result.get("Errors"):
                    raise RuntimeError("restore_objects_cleanup_failed")
        storage.delete_bucket(Bucket=bucket)
        conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(database)))
    return {"collections": names, "database": database, "bucket": bucket}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path)
    parser.add_argument("--keep", action="store_true", help="Keep the restored copy for inspection")
    args = parser.parse_args()
    source = args.backup.resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    settings = get_settings()
    suffix = uuid.uuid4().hex[:10]
    database, bucket = f"goavisa_restore_{suffix}", f"goavisa-restore-{suffix}"
    with psycopg.connect(settings.database_url.get_secret_value(), autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {} OWNER goavisa").format(sql.Identifier(database)))
    with (source / "postgres.dump").open("rb") as dump:
        subprocess.run(
            [
                "docker",
                "compose",
                "exec",
                "-T",
                "postgres",
                "pg_restore",
                "-U",
                "goavisa",
                "-d",
                database,
                "--no-owner",
                "--no-acl",
                "--exit-on-error",
            ],
            cwd=ROOT,
            stdin=dump,
            check=True,
        )
    params = conninfo_to_dict(settings.database_url.get_secret_value())
    params["dbname"] = database
    restored = settings.model_copy(
        update={
            "database_url": SecretStr(make_conninfo(**params)),
            "s3_bucket": bucket,
            "langfuse_enabled": False,
        }
    )
    initialize_bucket(restored)
    with psycopg.connect(restored.database_url.get_secret_value(), row_factory=dict_row) as conn:
        for obj in manifest["objects"]:
            data = (source / "objects" / obj["sha256"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == obj["sha256"]
            saved = save_original(restored, data, obj["media_type"])
            assert (
                read_original(
                    restored,
                    key=saved["object_key"],
                    version=saved["object_version"],
                    sha256=saved["sha256"],
                )
                == data
            )
            conn.execute(
                "UPDATE source_revisions SET object_key=%s,object_version=%s "
                "WHERE object_key=%s AND object_version=%s",
                (
                    saved["object_key"],
                    saved["object_version"],
                    obj["object_key"],
                    obj["object_version"],
                ),
            )
        with closing(QdrantClient(settings.qdrant_url, timeout=120)) as client:
            for collection in manifest["collections"]:
                name = f"restore_{suffix}_{collection['name']}"
                with (source / collection["file"]).open("rb") as snapshot:
                    response = httpx.post(
                        f"{settings.qdrant_url}/collections/{name}/snapshots/upload",
                        params={"priority": "snapshot", "wait": "true"},
                        files={"snapshot": (collection["file"], snapshot)},
                        timeout=120,
                    )
                    response.raise_for_status()
                assert client.count(name, exact=True).count == collection["count"]
                conn.execute(
                    "UPDATE corpus_publications SET collection=%s WHERE collection=%s",
                    (name, collection["name"]),
                )
        counts = {
            table: conn.execute(
                sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(table))
            ).fetchone()["n"]
            for table in manifest["counts"]
        }
        assert counts == manifest["counts"]
    app = create_app(restored)
    with TestClient(app, backend_options={"loop_factory": asyncio.SelectorEventLoop}) as client:
        assert client.get("/health").status_code == 200
        assert len(client.get("/api/v1/admin/documents").json()["documents"]) == 36

        async def checkpoints():
            async with app.state.pool.connection() as conn:
                rows = await (
                    await conn.execute(
                        "SELECT id,checkpoint_id FROM app_conversations "
                        "WHERE checkpoint_id IS NOT NULL LIMIT 5"
                    )
                ).fetchall()
            for row in rows:
                checkpoint = await app.state.saver.aget_tuple(
                    {
                        "configurable": {
                            "thread_id": str(row["id"]),
                            "checkpoint_id": row["checkpoint_id"],
                        }
                    }
                )
                assert checkpoint is not None
            return len(rows)

        restored_checkpoints = client.portal.call(checkpoints)
    report = {
        "backup": str(source),
        "database": database,
        "bucket": bucket,
        "collections_prefix": f"restore_{suffix}_",
        "counts": counts,
        "verified_checkpoints": restored_checkpoints,
        "passed": True,
    }
    if not args.keep:
        report["cleanup"] = cleanup_copy(settings, report)
    (ROOT / "storage/restore-report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
