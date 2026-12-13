"""Provision local Langfuse using its official environment-driven bootstrap."""

import secrets
import uuid

import psycopg
from botocore.exceptions import ClientError
from dotenv import dotenv_values, set_key
from psycopg import sql

from goavisa.files import s3_client
from goavisa.settings import ROOT, get_settings

values = dotenv_values(ROOT / ".env")
defaults = {
    "GOAVISA_LANGFUSE_DB_PASSWORD": secrets.token_urlsafe(32),
    "GOAVISA_LANGFUSE_SALT": secrets.token_hex(32),
    "GOAVISA_LANGFUSE_ENCRYPTION_KEY": secrets.token_hex(32),
    "GOAVISA_LANGFUSE_AUTH_SECRET": secrets.token_urlsafe(32),
    "GOAVISA_CLICKHOUSE_PASSWORD": secrets.token_urlsafe(32),
    "GOAVISA_LANGFUSE_ADMIN_PASSWORD": secrets.token_urlsafe(24),
    "GOAVISA_LANGFUSE_PUBLIC_KEY": "pk-lf-" + str(uuid.uuid4()),
    "GOAVISA_LANGFUSE_SECRET_KEY": "sk-lf-" + str(uuid.uuid4()),
    "GOAVISA_LANGFUSE_URL": "http://localhost:3001",
}
for key, default in defaults.items():
    if not values.get(key):
        set_key(ROOT / ".env", key, default)
        values[key] = default
settings = get_settings()
with psycopg.connect(settings.database_url.get_secret_value(), autocommit=True) as conn:
    if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname='langfuse'").fetchone():
        conn.execute("CREATE ROLE langfuse LOGIN")
    conn.execute(
        sql.SQL("ALTER ROLE langfuse PASSWORD {}").format(
            sql.Literal(values["GOAVISA_LANGFUSE_DB_PASSWORD"])
        )
    )
    if not conn.execute("SELECT 1 FROM pg_database WHERE datname='langfuse'").fetchone():
        conn.execute("CREATE DATABASE langfuse OWNER langfuse")
client = s3_client(settings)
try:
    client.head_bucket(Bucket="langfuse")
except ClientError as error:
    if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
        raise
    client.create_bucket(Bucket="langfuse")
print("Local Langfuse database, bucket, and credentials configured; values remain in .env")
