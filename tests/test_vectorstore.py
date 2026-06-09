import numpy as np
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.retrieval import StoredChunk


def _norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _build():
    vs = VectorStore(dim=3)
    chunks = [
        StoredChunk(chunk_id="d1::p1::c0", doc_id="d1", title="Doc One", page=1, text="apple banana"),
        StoredChunk(chunk_id="d1::p2::c0", doc_id="d1", title="Doc One", page=2, text="cherry date"),
        StoredChunk(chunk_id="d2::p1::c0", doc_id="d2", title="Doc Two", page=1, text="banana split"),
    ]
    vecs = np.vstack([_norm([1, 0, 0]), _norm([0, 1, 0]), _norm([0.9, 0.1, 0])])
    vs.add(chunks, vecs)
    vs.set_document("d1", "Doc One", {1: "apple banana", 2: "cherry date"})
    vs.set_document("d2", "Doc Two", {1: "banana split"})
    vs.build_keyword_index()
    return vs


def test_dense_search_ranks_nearest():
    vs = _build()
    hits = vs.search(_norm([1, 0, 0]), "apple", k=2, hybrid=False)
    assert hits[0].chunk_id == "d1::p1::c0"


def test_hybrid_uses_keyword_signal():
    vs = _build()
    # query vector closest to d1::p1, but keyword 'banana split' favors d2
    hits = vs.search(_norm([1, 0, 0]), "banana split", k=3, hybrid=True, alpha=0.5)
    ids = [h.chunk_id for h in hits]
    assert "d2::p1::c0" in ids


def test_doc_filter():
    vs = _build()
    hits = vs.search(_norm([1, 0, 0]), "banana", k=5, hybrid=True, doc_id="d2")
    assert all(h.doc_id == "d2" for h in hits)


def test_get_chunk_and_document():
    vs = _build()
    assert vs.get_chunk("d1::p2::c0").text == "cherry date"
    assert vs.get_chunk("nope") is None
    doc = vs.get_document("d1", pages=[2])
    assert doc["sections"] == [{"page": 2, "text": "cherry date"}]
    assert vs.chunk_ids_on("d1", 1) == ["d1::p1::c0"]


def test_persistence_roundtrip(tmp_path):
    vs = _build()
    vs.save(tmp_path)
    assert VectorStore.exists(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded.chunks) == 3
    assert loaded.doc_ids() == ["d1", "d2"]
    assert loaded.get_chunk("d2::p1::c0").text == "banana split"
    hits = loaded.search(_norm([0, 1, 0]), "cherry", k=1, hybrid=False)
    assert hits[0].chunk_id == "d1::p2::c0"
