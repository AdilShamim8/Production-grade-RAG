"""Vector store: lifecycle operations against a fake Qdrant client."""

from __future__ import annotations

import pytest

from rag_engine.core.vector_store import (
    DimensionMismatchError,
    QdrantStorage,
    point_id,
    source_filter,
)


class FakeCollections:
    def __init__(self, names):
        self.collections = [type("C", (), {"name": n})() for n in names]


class FakeInfo:
    def __init__(self, size):
        params = type("P", (), {})()
        vectors = type("V", (), {"size": size})()
        params.vectors = vectors
        self.config = type("CF", (), {"params": params})()


def _condition_matches(payload: dict, condition) -> bool:
    match = getattr(condition, "match", None)
    if match is not None:
        return payload.get(condition.key) == match.value
    rng = getattr(condition, "range", None)
    if rng is not None:
        value = payload.get(condition.key)
        if value is None:
            return False
        if rng.gte is not None and value < rng.gte:
            return False
        if rng.lte is not None and value > rng.lte:
            return False
        return True
    return True


def _filter_matches(payload: dict, flt) -> bool:
    if flt is None or not getattr(flt, "must", None):
        return True
    return all(_condition_matches(payload, c) for c in flt.must)


class FakeClient:
    """Minimal QdrantClient double used for unit tests."""

    def __init__(self, existing=None, dim=768):
        self.created = []
        self.existing = existing or []
        self.dim = dim
        self.points = []
        self.deleted_selectors = []
        self.scrolls = []
        self.count_filters = []
        self.payload_indexes = []

    def get_collections(self):
        return FakeCollections(self.existing)

    def collection_exists(self, name):
        return name in self.existing

    def get_collection(self, name):
        return FakeInfo(self.dim)

    def create_collection(self, collection_name, vectors_config):
        self.created.append((collection_name, vectors_config.size))
        self.existing.append(collection_name)

    def create_payload_index(self, collection_name, field_name, field_schema):
        self.payload_indexes.append((collection_name, field_name))

    def upsert(self, collection_name, points):
        # Real Qdrant upsert REPLACES points with the same id; mirror that.
        by_id = {p.id: p for p in self.points}
        for p in points:
            by_id[p.id] = p
        self.points = list(by_id.values())

    def delete(self, collection_name, points_selector):
        self.deleted_selectors.append(points_selector)
        self.points = [
            p for p in self.points
            if not _filter_matches(p.payload, points_selector)
        ]

    def count(self, collection_name, count_filter=None, exact=True):
        self.count_filters.append(count_filter)
        pts = [p for p in self.points if _filter_matches(p.payload, count_filter)]
        return type("N", (), {"count": len(pts)})()

    def scroll(
        self,
        collection_name,
        scroll_filter=None,
        limit=256,
        with_payload=True,
        offset=None,
    ):
        self.scrolls.append(scroll_filter)
        pts = [
            p for p in self.points if _filter_matches(p.payload, scroll_filter)
        ]
        return list(pts), None

    def query_points(self, collection_name, query, with_payload=True, limit=5, query_filter=None):
        pts = [p for p in self.points if _filter_matches(p.payload, query_filter)]

        class R:
            pass

        results = []
        for i, p in enumerate(pts[:limit]):
            r = R()
            r.id = p.id
            r.payload = p.payload
            r.score = 1.0 - i * 0.1
            results.append(r)

        return type("Resp", (), {"points": results})()

    def close(self):
        pass


def _make_points(client, source, texts):
    from qdrant_client.models import PointStruct

    for i, t in enumerate(texts):
        client.points.append(
            PointStruct(
                id=point_id(source, i),
                vector=[0.1, 0.2, 0.3],
                payload={"source": source, "text": t, "page": i + 1, "chunk_index": i},
            )
        )


def test_creates_collection_with_configured_dim(monkeypatch):
    monkeypatch.setenv("EMBED_DIM", "768")
    fake = FakeClient()
    QdrantStorage(collection="docs", dim=768, client=fake)
    assert fake.created == [("docs", 768)]
    assert ("docs", "source") in fake.payload_indexes


def test_existing_collection_with_matching_dim_ok():
    fake = FakeClient(existing=["docs"], dim=768)
    QdrantStorage(collection="docs", dim=768, client=fake)


def test_dimension_mismatch_refused_clearly():
    """G-016: mixing embedding spaces must fail loudly, not at query time."""
    fake = FakeClient(existing=["docs"], dim=768)
    with pytest.raises(DimensionMismatchError, match="768-dim"):
        QdrantStorage(collection="docs", dim=3072, client=fake)


def test_upsert_then_search_returns_contract():
    fake = FakeClient(existing=["docs"], dim=768)
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    _make_points(fake, "report.pdf", ["budget is 42 million", "launch is March"])
    result = storage.search([0.1, 0.2, 0.3], top_k=5)
    assert set(result.keys()) >= {"contexts", "sources", "records"}
    assert result["contexts"] == ["budget is 42 million", "launch is March"]
    assert result["sources"] == ["report.pdf"]
    assert result["records"][0]["page"] == 1


def test_search_source_pushdown_filters_before_top_k():
    fake = FakeClient(existing=["docs"], dim=768)
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    _make_points(fake, "a.pdf", ["alpha content"])
    _make_points(fake, "b.pdf", ["beta content"])
    result = storage.search([0.1, 0.2, 0.3], top_k=1, source="b.pdf")
    # Only b.pdf points were considered at all, despite top_k=1.
    assert result["contexts"] == ["beta content"]
    assert result["sources"] == ["b.pdf"]


def test_owner_scoped_search():
    fake = FakeClient(existing=["docs"], dim=768)
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    from qdrant_client.models import PointStruct

    fake.points.append(
        PointStruct(
            id=point_id("s.pdf", 0),
            vector=[0.1, 0.2, 0.3],
            payload={"source": "s.pdf", "text": "owned text", "owner": "alice"},
        )
    )
    fake.points.append(
        PointStruct(
            id=point_id("s2.pdf", 0),
            vector=[0.1, 0.2, 0.3],
            payload={"source": "s2.pdf", "text": "other text", "owner": "bob"},
        )
    )
    result = storage.search([0.1, 0.2, 0.3], top_k=10, owner="alice")
    assert result["sources"] == ["s.pdf"]


def test_delete_by_source_returns_count_and_removes():
    fake = FakeClient(existing=["docs"], dim=768)
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    _make_points(fake, "victim.pdf", ["v1", "v2"])
    _make_points(fake, "keeper.pdf", ["k1"])
    deleted = storage.delete_by_source("victim.pdf")
    assert deleted == 2
    assert [p.payload["source"] for p in fake.points] == ["keeper.pdf"]
    assert storage.count() == 1


def test_upsert_owner_stamping():
    fake = FakeClient(existing=["docs"], dim=768)
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    storage.upsert(["id1"], [[0.1, 0.2, 0.3]], [{"source": "s", "text": "t"}], owner="alice")
    assert fake.points[0].payload["owner"] == "alice"


def test_upsert_length_mismatch_rejected():
    fake = FakeClient(existing=["docs"], dim=768)
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    with pytest.raises(ValueError):
        storage.upsert(["a", "b"], [[0.1]], [{"t": 1}])


def test_scroll_sources_aggregates():
    fake = FakeClient(existing=["docs"], dim=768)
    storage = QdrantStorage(collection="docs", dim=768, client=fake)
    _make_points(fake, "one.pdf", ["a", "b"])
    _make_points(fake, "two.pdf", ["c"])
    listing = storage.scroll_sources()
    sources = {item["source"]: item for item in listing}
    assert sources["one.pdf"]["chunks"] == 2
    assert sources["two.pdf"]["chunks"] == 1


def test_point_id_deterministic():
    assert point_id("s.pdf", 3) == point_id("s.pdf", 3)
    assert point_id("s.pdf", 3) != point_id("s.pdf", 4)
    assert point_id("s.pdf", 3) != point_id("t.pdf", 3)


def test_source_filter_builds_match():
    flt = source_filter("x.pdf")
    assert flt.must[0].key == "source"
    assert flt.must[0].match.value == "x.pdf"
