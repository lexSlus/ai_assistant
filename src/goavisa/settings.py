from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class ModelPolicy(BaseModel):
    """Public model/execution policy shared by construction and configuration identity."""

    openai_model: str = "gpt-5.4-mini"
    model_provider: Literal["openai", "ollama"] = "openai"
    model_api: Literal["responses", "chat_completions"] = "responses"
    query_model: str | None = None
    query_reasoning_effort: str = "low"
    review_model: str | None = None
    memory_model: str | None = None
    summary_model: str | None = None
    document_model: str | None = None
    document_reasoning_effort: str | None = None
    document_max_output_tokens: int | None = Field(default=None, ge=256)
    reasoning_effort: str = "low"
    model_timeout: float = Field(default=60, gt=0)
    request_timeout: float = Field(default=190, gt=0)
    max_output_tokens: int = Field(default=4096, ge=256)
    query_max_output_tokens: int | None = Field(default=None, ge=256)
    review_max_output_tokens: int | None = Field(default=None, ge=256)
    review_recovery_max_output_tokens: int = Field(default=8192, ge=256)
    compound_instruction_max_output_tokens: int = Field(default=12288, ge=256)
    compound_answer_max_revisions: int = Field(default=2, ge=1, le=2)
    # Experimental: source auditing has not passed live completeness/latency acceptance.
    compound_procedure_enabled: bool = False
    hierarchical_procedure_enabled: bool = False
    max_model_calls: int = Field(default=8, ge=1)
    max_total_model_calls: int = Field(default=10, ge=3)
    max_tool_calls: int = Field(default=16, ge=1)
    answer_review_enabled: bool = False
    focused_answer_review_enabled: bool = False
    # Opt-in candidate: reading mechanics are verified, semantic acceptance is incomplete.
    research_state_enabled: bool = False
    research_line_review_enabled: bool = False
    focused_review_max_output_tokens: int = Field(default=8192, ge=256)
    focused_revision_reasoning_effort: Literal['low', 'medium', 'high'] | None = 'low'
    # Source-first extraction is an opt-in experiment until semantic acceptance passes.
    procedure_requirements_enabled: bool = False
    procedure_model: str | None = None
    procedure_review_model: str | None = None
    procedure_reasoning_effort: str | None = None
    procedure_review_reasoning_effort: str | None = None
    procedure_review_max_output_tokens: int | None = Field(default=None, ge=256)
    procedure_review_timeout: float | None = Field(default=None, gt=0)
    procedure_review_units_per_call: int = Field(default=48, ge=1)
    procedure_review_work_tokens_per_call: int = Field(default=6144, ge=256)
    procedure_review_max_concurrency: int = Field(default=2, ge=1, le=8)
    procedure_max_output_tokens: int = Field(default=8192, ge=256)
    procedure_max_documents: int = Field(default=6, ge=1, le=12)
    procedure_max_source_chars: int = Field(default=90000, ge=1000)
    summary_trigger_tokens: int = Field(default=64000, ge=1000)
    summary_keep_tokens: int = Field(default=24000, ge=256)


class Settings(BaseSettings, ModelPolicy):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="GOAVISA_", extra="ignore")
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    local_user_id: uuid.UUID
    database_url: SecretStr
    qdrant_url: str = "http://127.0.0.1:6336"
    redis_url: str = "redis://127.0.0.1:6381/0"
    toolbox_url: str = "http://127.0.0.1:5001"
    s3_endpoint: str = "http://127.0.0.1:8335"
    s3_access_key: SecretStr = SecretStr("")
    s3_secret_key: SecretStr = SecretStr("")
    s3_bucket: str = "goavisa-documents"
    langfuse_enabled: bool = False
    langfuse_url: str = "http://localhost:3001"
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    embedding_model: str = "BAAI/bge-m3"
    embedding_revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_revision: str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    reranker_device: str = "cpu"
    chunk_tokens: int = Field(default=768, ge=128, le=2048)
    embedding_batch_size: int = Field(default=8, ge=1)
    model_threads: int = Field(default=4, ge=1)

    def model_policy(self) -> ModelPolicy:
        return ModelPolicy(**{name: getattr(self, name) for name in ModelPolicy.model_fields})


@lru_cache
def get_settings() -> Settings:
    return Settings()
