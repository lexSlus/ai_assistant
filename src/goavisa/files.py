"""S3 SDK integration; object versions and SHA identify the original source bytes."""

from __future__ import annotations

import hashlib

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from goavisa.settings import Settings


def s3_client(settings: Settings):
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key.get_secret_value(),
        aws_secret_access_key=settings.s3_secret_key.get_secret_value(),
        region_name="us-east-1",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 2, "mode": "standard"},
        ),
    )


def initialize_bucket(settings: Settings):
    client = s3_client(settings)
    try:
        client.head_bucket(Bucket=settings.s3_bucket)
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        client.create_bucket(Bucket=settings.s3_bucket)
    client.put_bucket_versioning(
        Bucket=settings.s3_bucket, VersioningConfiguration={"Status": "Enabled"}
    )


def save_original(settings: Settings, content: bytes, media_type: str) -> dict[str, str]:
    client = s3_client(settings)
    digest = hashlib.sha256(content).hexdigest()
    key = f"originals/{digest}"
    try:
        obj = client.head_object(Bucket=settings.s3_bucket, Key=key)
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        obj = client.put_object(
            Bucket=settings.s3_bucket,
            Key=key,
            Body=content,
            ContentType=media_type,
            Metadata={"sha256": digest},
        )
    version = obj.get("VersionId")
    if not version:
        raise RuntimeError("source_bucket_versioning_required")
    return {"sha256": digest, "object_key": key, "object_version": version}


def read_original(settings: Settings, *, key: str, version: str, sha256: str) -> bytes:
    result = s3_client(settings).get_object(Bucket=settings.s3_bucket, Key=key, VersionId=version)
    content = result["Body"].read()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError("source_checksum_mismatch")
    return content
