"""Ready LangChain/Qdrant hybrid retrieval and SentenceTransformers reranking."""

from __future__ import annotations

from cachetools.func import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder

from goavisa.settings import Settings


@lru_cache(maxsize=2)
def embeddings(model: str, revision: str, batch_size: int, threads: int):
    import torch

    torch.set_num_threads(threads)
    return HuggingFaceEmbeddings(
        model_name=model,
        model_kwargs={"device": "cpu", "revision": revision},
        encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
    )


@lru_cache(maxsize=1)
def sparse_embeddings():
    return FastEmbedSparse(model_name="Qdrant/bm25")


def vector_store(settings: Settings, collection: str):
    return QdrantVectorStore(
        QdrantClient(url=settings.qdrant_url, timeout=120),
        collection,
        embedding=embeddings(
            settings.embedding_model,
            settings.embedding_revision,
            settings.embedding_batch_size,
            settings.model_threads,
        ),
        sparse_embedding=sparse_embeddings(),
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )


@lru_cache(maxsize=1)
def reranker(model: str, revision: str, device: str = "cpu"):
    return CrossEncoder(model, revision=revision, device=device, max_length=2048)


def search(settings: Settings, collection: str, query: str, document_id: str = "") -> list[dict]:
    from qdrant_client import models

    scope = None
    if document_id:
        scope = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.document_id", match=models.MatchValue(value=document_id)
                )
            ]
        )
    documents = vector_store(settings, collection).similarity_search(query, k=20, filter=scope)
    if not documents:
        return []
    ranked = reranker(
        settings.reranker_model, settings.reranker_revision, settings.reranker_device
    ).rank(query, [doc.page_content for doc in documents], top_k=5, batch_size=4)
    return [
        {
            **documents[item["corpus_id"]].metadata,
            "text": documents[item["corpus_id"]].page_content,
            "ranking_score": float(item["score"]),
        }
        for item in ranked
    ]
