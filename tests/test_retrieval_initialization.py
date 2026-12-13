"""Concurrent first searches must share one model instance, including the cold cache."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep

import pytest

from goavisa import retrieval


@pytest.mark.parametrize(
    "factory,constructor,args",
    [
        ("embeddings", "HuggingFaceEmbeddings", ("fixture", "revision", 8, 1)),
        ("sparse_embeddings", "FastEmbedSparse", ()),
        ("reranker", "CrossEncoder", ("fixture", "revision")),
    ],
)
def test_parallel_cold_requests_construct_model_once(monkeypatch, factory, constructor, args):
    start, mutex = Barrier(4), Lock()
    instances = []

    def construct(*_args, **_kwargs):
        instance = object()
        with mutex:
            instances.append(instance)
        sleep(0.1)  # Model loading releases the GIL; expose the original cache-miss race.
        return instance

    monkeypatch.setattr(retrieval, constructor, construct)
    load = getattr(retrieval, factory)
    load.cache_clear()

    def request(_):
        start.wait(timeout=5)
        return load(*args)

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(request, range(4)))
        assert len(instances) == 1
        assert all(result is instances[0] for result in results)
    finally:
        load.cache_clear()
