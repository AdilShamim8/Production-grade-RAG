"""Packaged thin-client Streamlit UI.

Fixes gap G-008: the previous UI posted to ``/documents/ingest`` and
``/query`` while the app factory mounts routers under ``/api/v1``. The
base URL is now configurable via ``RAG_ENGINE_API_BASE``.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

API_BASE = os.getenv("RAG_ENGINE_API_BASE", "http://127.0.0.1:8000")


def save_uploaded_pdf(uploaded_file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    output = uploads_dir / uploaded_file.name
    output.write_bytes(uploaded_file.getbuffer())
    return output


st.set_page_config(page_title="RAG Engine", page_icon="📄", layout="centered")
st.title("RAG Engine")
st.caption("Upload documents and ask grounded questions.")

st.subheader("1) Ingest document")
uploaded = st.file_uploader(
    "Choose a PDF or text file", type=["pdf", "txt", "md"], accept_multiple_files=False
)
if uploaded is not None:
    file_path = save_uploaded_pdf(uploaded)
    if st.button("Ingest"):
        try:
            response = requests.post(
                f"{API_BASE}/api/v1/documents/ingest",
                json={"pdf_path": str(file_path.resolve()), "source_id": file_path.name},
                timeout=120,
            )
            if response.ok:
                st.success(f"Ingested {response.json().get('ingested', 0)} chunks")
            else:
                st.error(response.text)
        except requests.RequestException as exc:
            st.error(f"RAG Engine API unreachable at {API_BASE}: {exc}")

st.subheader("2) Query")
question = st.text_input("Question")
top_k = st.number_input("Top K", min_value=1, max_value=20, value=5, step=1)
if st.button("Ask") and question.strip():
    try:
        response = requests.post(
            f"{API_BASE}/api/v1/query/query",
            json={"question": question.strip(), "top_k": int(top_k)},
            timeout=120,
        )
        if response.ok:
            data = response.json()
            mode = data.get("mode", "model")
            st.write(data.get("answer", ""))
            if mode != "model":
                st.caption(
                    f"Answer mode: {mode}"
                    + (f" ({data.get('degraded_reason')})" if data.get("degraded_reason") else "")
                )
            st.caption(f"Query time: {data.get('query_time_ms', 0)} ms")
            if data.get("sources"):
                st.caption("Sources")
                for source in data["sources"]:
                    page = f", page {source.get('page')}" if source.get("page") else ""
                    st.write(f"- {source.get('source', 'unknown')}{page}")
        else:
            st.error(response.text)
    except requests.RequestException as exc:
        st.error(f"RAG Engine API unreachable at {API_BASE}: {exc}")
