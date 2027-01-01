# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""The input guard guesses 4 characters per token. A lockfile or other dense
JSON has fewer, so the model can still refuse a text the guard let through."""

import pytest

from openviking.models.embedder.base import embed_to_fit

TOO_LARGE = "litellm.ContextWindowExceededError: Max Input Tokens=32000, Got=50830"


class _Embedder:
    def __init__(self, max_chars, error=TOO_LARGE):
        self.max_chars = max_chars
        self.error = error
        self.tried = []

    def prepare_embedding_input(self, text):
        return text

    async def embed_async(self, text, is_query=False):
        self.tried.append(len(text))
        if len(text) > self.max_chars:
            raise RuntimeError(self.error)
        return "vector"


@pytest.mark.asyncio
async def test_a_dense_file_is_embedded_from_its_start():
    embedder = _Embedder(max_chars=40_000)
    assert await embed_to_fit(embedder, "x" * 128_000) == "vector"
    assert embedder.tried == [128_000, 64_000, 32_000]


@pytest.mark.asyncio
async def test_a_text_that_fits_is_sent_once():
    embedder = _Embedder(max_chars=40_000)
    await embed_to_fit(embedder, "x" * 100)
    assert embedder.tried == [100]


@pytest.mark.asyncio
async def test_another_error_is_not_retried():
    embedder = _Embedder(max_chars=0, error="Error code: 401 - invalid key")
    with pytest.raises(RuntimeError, match="401"):
        await embed_to_fit(embedder, "x" * 128_000)
    assert embedder.tried == [128_000]


@pytest.mark.asyncio
async def test_it_gives_up_when_a_short_text_is_refused_too():
    embedder = _Embedder(max_chars=0)
    with pytest.raises(RuntimeError, match="ContextWindowExceeded"):
        await embed_to_fit(embedder, "x" * 128_000)
    assert len(embedder.tried) < 10
