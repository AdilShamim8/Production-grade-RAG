"""Make the packaged ``rag_engine`` importable from a repo checkout.

The repository hosts two runtimes: the root flat application and the
``rag-engine`` package (canonical engine). When the engine has not been
pip-installed (plain ``streamlit run streamlit_app.py`` or
``uvicorn main:app`` from the repo root, as documented in the README),
this module adds the packaged ``src/`` directory to ``sys.path`` so the
root modules can import it. A pip-installed engine always wins: the path
is only appended when ``rag_engine`` is not already importable.

ADR: docs/decisions/0002-canonical-engine-consolidation.md
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def ensure_engine_importable() -> bool:
    if importlib.util.find_spec("rag_engine") is not None:
        return True  # installed engine takes precedence
    src = Path(__file__).resolve().parent / "rag-engine" / "src"
    src_str = str(src)
    if src.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)
    return importlib.util.find_spec("rag_engine") is not None


ensure_engine_importable()
