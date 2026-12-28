"""FastAPI application factory for the packaged RAG engine.

Fixes from the previous version (gap G-009): the logging middleware and
exception handlers existed but were never registered; they are wired in
here so requests are actually logged and unhandled errors return the
custom JSON envelope.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag_engine.api.middleware.error_handler import register_exception_handlers
from rag_engine.api.middleware.logging import LoggingMiddleware
from rag_engine.api.routes import documents, health, query, status
from rag_engine.config import get_settings
from rag_engine.utils.logger import get_logger

logger = get_logger(__name__)

START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG Engine...")
    yield
    logger.info("Shutting down RAG Engine...")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RAG Engine",
        description="Production-grade Retrieval-Augmented Generation API",
        version="0.2.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(LoggingMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router, tags=["Health"])
    app.include_router(documents.router, prefix="/api/v1", tags=["Documents"])
    app.include_router(query.router, prefix="/api/v1", tags=["Query"])
    app.include_router(status.router, prefix="/api/v1", tags=["Status"])
    return app


app = create_app()
