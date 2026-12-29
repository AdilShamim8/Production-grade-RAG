"""Inngest workflow functions execute correctly with a fake step runner.

The durable-execution workstream adds full retry/idempotency tests; this
suite verifies the composed step logic itself (the parts the dev-server
would run): confined resolution, load-and-chunk, embed-and-upsert with
duplicate detection, and the query function's search+answer steps.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("inngest")


class FakeStep:
    """Minimal ctx.step double: runs the callable immediately."""

    async def run(self, _name, fn, output_type=None):
        result = fn() if callable(fn) else fn
        if output_type is not None and hasattr(output_type, "model_validate"):
            return output_type.model_validate(result)
        return result


class FakeEvent:
    def __init__(self, data):
        self.data = data


class FakeCtx:
    def __init__(self, data):
        self.event = FakeEvent(data)
        self.step = FakeStep()


def test_ingest_function_steps(client, sample_doc, monkeypatch):
    import main

    ctx = FakeCtx({"pdf_path": str(sample_doc), "source_id": sample_doc.name})
    result = asyncio.run(main.rag_ingest_pdf_impl(ctx))
    assert result["ingested"] >= 1
    assert result["source_id"] == sample_doc.name

    # Duplicate event: same content is skipped without re-embedding.
    result2 = asyncio.run(
        main.rag_ingest_pdf_impl(FakeCtx({"pdf_path": str(sample_doc)}))
    )
    assert result2["duplicate"] is True
    assert result2["ingested"] == 0


def test_ingest_function_rejects_traversal(client, monkeypatch):
    import main

    ctx = FakeCtx({"pdf_path": "../../etc/passwd"})
    with pytest.raises(Exception):
        asyncio.run(main.rag_ingest_pdf_impl(ctx))


def test_query_function_steps(client, sample_doc):
    import main

    asyncio.run(main.rag_ingest_pdf_impl(FakeCtx({"pdf_path": str(sample_doc)})))
    ctx = FakeCtx({"question": "what is the quarterly budget?", "top_k": 5})
    result = asyncio.run(main.rag_query_pdf_ai_impl(ctx))
    assert "42" in result["answer"]
    assert result["num_contexts"] >= 1
    assert result["sources"]
