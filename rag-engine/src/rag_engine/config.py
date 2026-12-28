"""Application configuration for the RAG engine.

Design notes
------------
- **Import without secrets.** The previous implementation instantiated
  ``Settings()`` at import time with a required ``openai_api_key`` field,
  which made ``import rag_engine`` fail without credentials. Keys are now
  optional at the config layer and are validated by the provider that
  needs them, at call time.
- **Environment compatibility.** Field names match the environment
  vocabulary of the root application exactly (``LLM_PROVIDER``,
  ``EMBED_PROVIDER``, ``EMBED_DIM``, ``QDRANT_PATH``, ...), so the flat
  app's compatibility wrappers and the packaged API share one
  configuration vocabulary. pydantic-settings matches field names to
  environment variables case-insensitively.
- **Fresh reads per call.** ``get_settings()`` deliberately does not cache:
  the Streamlit app persists provider changes to ``.env`` at runtime and
  expects the next request to honour them without a process restart.
  ``Settings()`` construction is cheap; correctness wins.
- **Derived embedding dimension.** ``EMBED_DIM`` is optional; when unset it
  is derived from the embedding provider default so operators do not have
  to keep the table in their heads.
"""

from __future__ import annotations

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLM_PROVIDERS = ("openai", "gemini", "claude", "ollama", "local")
EMBED_PROVIDERS = ("openai", "gemini", "ollama", "local")


def default_embed_dim(provider: str) -> int:
    """Default vector dimension per embedding provider.

    openai -> text-embedding-3-large (3072); gemini/ollama/local -> 768.
    """
    if provider in {"gemini", "ollama", "local"}:
        return 768
    return 3072


class Settings(BaseSettings):
    """All runtime configuration, sourced from the environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM generation ---
    llm_provider: str = "openai"
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-1.5-flash"
    claude_model: str = "claude-3-5-sonnet-latest"
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=1)

    # --- API keys (validated by the provider that needs them) ---
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    anthropic_api_key: str | None = None
    ollama_api_key: str | None = None

    # --- Embeddings ---
    embed_provider: str = "openai"
    embed_model: str = "text-embedding-3-large"
    gemini_embed_model: str = "models/text-embedding-004"
    ollama_embed_model: str = "nomic-embed-text"
    embed_dim: int | None = Field(default=None, ge=2)

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "docs"
    qdrant_path: str = "qdrant_storage"

    # --- Document processing ---
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)

    # --- Uploads ---
    uploads_dir: str = "uploads"
    max_upload_size_mb: float = Field(default=50.0, gt=0)

    # --- Retrieval ---
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_search_multiplier: int = Field(default=4, ge=1)
    retrieval_strategy: str = Field(
        default="keyword",
        description="keyword = dense+keyword ranking (baseline); "
        "hybrid = dense + lexical fused with RRF",
    )

    # --- Context budget ---
    context_budget_chars: int = Field(default=12000, ge=500)

    # --- Provider transport ---
    provider_timeout_s: float = Field(default=30.0, gt=0, le=600)

    # --- API ---
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501"]
    )

    @field_validator("llm_provider", "embed_provider", mode="before")
    @classmethod
    def _lower(cls, v: str) -> str:
        return str(v).strip().lower()

    @field_validator("llm_provider")
    @classmethod
    def _validate_llm_provider(cls, v: str) -> str:
        if v not in LLM_PROVIDERS:
            raise ValueError(f"llm_provider must be one of {LLM_PROVIDERS}")
        return v

    @field_validator("embed_provider")
    @classmethod
    def _validate_embed_provider(cls, v: str) -> str:
        if v not in EMBED_PROVIDERS:
            raise ValueError(f"embed_provider must be one of {EMBED_PROVIDERS}")
        return v

    @field_validator("retrieval_strategy", mode="before")
    @classmethod
    def _lower_strategy(cls, v: str) -> str:
        return str(v).strip().lower()

    @field_validator("retrieval_strategy")
    @classmethod
    def _validate_strategy(cls, v: str) -> str:
        allowed = ("keyword", "hybrid")
        if v not in allowed:
            raise ValueError(f"retrieval_strategy must be one of {allowed}")
        return v

    @model_validator(mode="after")
    def _overlap_less_than_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return self

    @property
    def effective_embed_dim(self) -> int:
        """The vector dimension to use: explicit EMBED_DIM or provider default."""
        return self.embed_dim if self.embed_dim else default_embed_dim(self.embed_provider)


def get_settings() -> Settings:
    """Fresh settings on every call (honours runtime .env updates)."""
    return Settings()
