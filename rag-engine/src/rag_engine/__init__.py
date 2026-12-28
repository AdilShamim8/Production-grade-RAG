"""rag_engine — production RAG engine package.

Importing the package stays cheap (config only). Heavy API imports are
lazy through module ``__getattr__`` so embedding-only consumers (the root
app wrappers) do not pay for FastAPI/llama-index imports.
"""

from rag_engine.config import EMBED_PROVIDERS, LLM_PROVIDERS, Settings, get_settings

__version__ = "0.2.0"

__all__ = [
    "Settings",
    "get_settings",
    "LLM_PROVIDERS",
    "EMBED_PROVIDERS",
    "create_app",
    "__version__",
]


def __getattr__(name: str):
    if name == "create_app":
        from rag_engine.api.app import create_app

        return create_app
    raise AttributeError(f"module 'rag_engine' has no attribute '{name}'")
