"""Provider contract tests: request shapes, batching, retries, re-use.

No network, no keys — each provider's outbound request shape is verified
against a fake transport, so silent contract drift (wrong field, missing
system prompt, unbatched large corpora) fails a test instead of
surprising production.
"""

from __future__ import annotations

import pytest

import rag_engine.core.embeddings as emb
import rag_engine.core.generation as gen


class FakeEmbeddingResponse:
    def __init__(self, vectors):
        self.data = [
            type("Item", (), {"embedding": v})() for v in vectors
        ]


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, model, input):
        self.calls.append({"model": model, "input": list(input)})
        return FakeEmbeddingResponse([[0.1, 0.2] for _ in input])


class FakeOpenAIClient:
    def __init__(self, api_key=None):
        self.embeddings = FakeEmbeddings()
        self._key = api_key

    @property
    def api_key(self):
        return self._key


@pytest.fixture()
def fake_openai(monkeypatch):
    client = FakeOpenAIClient()
    created = []
    emb.reset_provider_caches()

    def factory(api_key=None, timeout=None):
        created.append(api_key)
        return client

    monkeypatch.setattr("openai.OpenAI", factory)
    yield client, created
    emb.reset_provider_caches()


def test_openai_embedding_contract_single_batch(monkeypatch, fake_openai):
    client, _created = fake_openai
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("EMBED_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    vectors = emb.embed_texts(["alpha", "beta", "gamma"])
    assert len(vectors) == 3
    call = client.embeddings.calls[0]
    assert call["model"] == "text-embedding-3-large"
    assert call["input"] == ["alpha", "beta", "gamma"]


def test_openai_embedding_batches_large_input(monkeypatch, fake_openai):
    """A 3000-text corpus must be sliced into 2048-sized batches."""
    client, _created = fake_openai
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("EMBED_MODEL", "text-embedding-3-small")

    texts = [f"text {i}" for i in range(3000)]
    vectors = emb.embed_texts(texts)
    assert len(vectors) == 3000
    sizes = [len(c["input"]) for c in client.embeddings.calls]
    assert sizes == [2048, 952]


def test_openai_client_is_reused(monkeypatch, fake_openai):
    client, created = fake_openai
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    emb.embed_texts(["a"])
    emb.embed_texts(["b"])
    assert len(created) == 1  # one client, connection reuse


def test_openai_embed_retries_transient(monkeypatch, fake_openai):
    client, _created = fake_openai
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr("time.sleep", lambda s: None)  # no real delays

    attempts = {"n": 0}

    def flaky_create(model, input):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("transient connection reset")
        return FakeEmbeddingResponse([[0.5] for _ in input])

    client.embeddings.create = flaky_create
    vectors = emb.embed_texts(["single"])
    assert vectors == [[0.5]]
    assert attempts["n"] == 3


def test_openai_embed_auth_error_is_not_retried(monkeypatch, fake_openai):
    client, _created = fake_openai
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-bad")
    monkeypatch.setattr("time.sleep", lambda s: None)

    class AuthenticationError(Exception):
        pass

    attempts = {"n": 0}

    def denied(model, input):
        attempts["n"] += 1
        raise AuthenticationError("invalid api key")

    client.embeddings.create = denied
    with pytest.raises(AuthenticationError):
        emb.embed_texts(["x"])
    assert attempts["n"] == 1  # permanent: raise immediately


# ---------------------------------------------------------------------------
# Generation contracts
# ---------------------------------------------------------------------------


class FakeChoice:
    def __init__(self, content):
        self.message = type("M", (), {"content": content})()


class FakeCompletion:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeCompletion("The budget is 42 million dollars.")


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


def test_openai_generation_contract(monkeypatch):
    from types import SimpleNamespace

    gen.reset_provider_caches()

    fake_chat = FakeChat()
    created = []

    def factory(api_key=None, timeout=None):
        created.append(api_key)
        return SimpleNamespace(chat=fake_chat)

    monkeypatch.setattr("openai.OpenAI", factory)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")

    result = gen.generate_answer_with_mode("Context:\n- budget is 42\n\nQuestion: q?")
    assert result.mode == gen.MODE_MODEL
    assert "42" in result.answer
    call = fake_chat.completions.calls[0]
    assert call["model"] == "gpt-4o-mini"
    assert call["messages"][0]["role"] == "system"
    assert "Answer ONLY from provided context" in call["messages"][0]["content"]
    assert call["messages"][1]["role"] == "user"
    assert len(created) == 1


def test_claude_generation_contract(monkeypatch):
    pytest.importorskip("anthropic")  # optional llm-providers extra
    calls = []

    class FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return type(
                "Resp",
                (),
                {"content": [type("B", (), {"type": "text", "text": "42 million"})()]},
            )()

    class FakeAnthropic:
        def __init__(self, api_key=None, timeout=None):
            self.messages = FakeMessages()

    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")
    gen.reset_provider_caches()
    monkeypatch.setenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest")
    monkeypatch.setattr("anthropic.Anthropic", FakeAnthropic)

    result = gen.generate_answer_with_mode("Context:\n- 42\n\nQuestion: q?")
    assert result.mode == gen.MODE_MODEL
    assert "42 million" in result.answer
    call = calls[0]
    assert call["model"] == "claude-3-5-sonnet-latest"
    assert "Answer ONLY from provided context" in call["system"]
    assert call["messages"] == [{"role": "user", "content": "Context:\n- 42\n\nQuestion: q?"}]


def test_ollama_generation_contract(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "json": json})

        class Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"message": {"content": "The budget is 42 million."}}

        return Resp()

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1")
    monkeypatch.setattr(gen.requests, "post", fake_post)

    result = gen.generate_answer_with_mode("Context:\n- 42\n\nQuestion: q?")
    assert result.mode == gen.MODE_MODEL
    assert "42 million" in result.answer
    call = calls[0]
    assert call["url"] == "http://127.0.0.1:11434/api/chat"
    assert call["json"]["model"] == "llama3.1"
    assert call["json"]["messages"][0]["role"] == "system"
    assert call["json"]["stream"] is False
