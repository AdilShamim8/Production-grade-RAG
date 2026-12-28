"""Health, readiness, metrics and latency observability endpoints."""

from __future__ import annotations


def test_health_reports_storage_and_providers(client):
    body = client.get("/api/health").json()
    assert body["status"] in {"healthy", "degraded"}
    assert body["storage"]["connected"] is True
    assert body["storage"]["mode"] in {"embedded", "remote"}
    assert body["embed_provider"] == "local"
    assert body["embed_dim"] == 768
    assert body["llm_provider"] == "local"
    assert body["uptime_seconds"] >= 0
    assert body["version"]


def test_readiness_true_when_storage_available(client):
    body = client.get("/api/readiness").json()
    assert body["ready"] is True
    assert body["storage_mode"] in {"embedded", "remote"}


def test_metrics_snapshot_tracks_query_latencies(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    before = client.get("/api/metrics").json()
    client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    )
    after = client.get("/api/metrics").json()
    assert after["counters"]["queries_total"] == before["counters"].get(
        "queries_total", 0
    ) + 1
    assert after["timers"]["retrieval"]["count"] > before["timers"].get(
        "retrieval", {"count": 0}
    )["count"]
    assert after["timers"]["retrieval"]["avg_ms"] > 0
    assert after["timers"]["generation"]["count"] >= 1


def test_query_response_carries_latency_breakdown(client, sample_doc):
    client.post("/api/local-ingest", json={"pdf_path": str(sample_doc)})
    body = client.post(
        "/api/local-query-ai",
        json={"question": "what is the quarterly budget?", "top_k": 5},
    ).json()
    latency = body["latency_ms"]
    assert latency["retrieval"] >= 0
    assert latency["generation"] >= 0
