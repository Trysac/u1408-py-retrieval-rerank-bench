import pytest

from py_retrieval_rerank_bench import (
    BenchError,
    Bm25Reranker,
    HashingEmbedder,
    ndcg_at_k,
    recall_at_k,
    run_benchmark,
    to_markdown,
)

DOCS = {
    "a": "cats purr softly",
    "b": "dogs bark loudly",
    "c": "stock markets fell today",
}
Q = {"q1": ("why do cats purr", {"a"}), "q2": ("dogs bark", {"b"})}


def test_recall() -> None:
    assert recall_at_k(["x", "a", "b"], {"a", "b"}, 2) == 0.5
    assert recall_at_k(["a"], set(), 1) == 0.0
    with pytest.raises(BenchError) as e:
        recall_at_k(["a"], {"a"}, 0)
    assert e.value.code == "bad_k"


def test_ndcg() -> None:
    assert ndcg_at_k(["a", "b"], {"a"}, 10) == 1.0
    v = ndcg_at_k(["x", "a"], {"a"}, 10)
    assert abs(v - 0.6309297535714574) < 1e-9
    assert ndcg_at_k(["a"], set(), 3) == 0.0
    with pytest.raises(BenchError):
        ndcg_at_k(["a"], {"a"}, 0)


def test_embedder_deterministic() -> None:
    a = HashingEmbedder(64, seed=1).embed(["hello world", ""])
    b = HashingEmbedder(64, seed=1).embed(["hello world", ""])
    assert (a == b).all()
    assert a[1].sum() == 0
    with pytest.raises(BenchError):
        HashingEmbedder(0)
    with pytest.raises(BenchError):
        HashingEmbedder().embed(["x" * 100_001])


def test_bm25() -> None:
    r = Bm25Reranker()
    s = r.score("cats", list(DOCS.values()))
    assert s[0] > s[1] == 0.0
    assert r.score("x", []) == []


def test_benchmark_seeded() -> None:
    def go() -> str:
        combos = {
            "hash": (HashingEmbedder(128, 3), None),
            "hash+bm25": (HashingEmbedder(128, 3), Bm25Reranker()),
        }
        return to_markdown(
            run_benchmark(DOCS, Q, combos, clock=lambda: 0.0, price_per_1k_tokens=0.5)
        )

    out = go()
    assert out == go()
    assert "| hash+bm25 | 1.000 | 1.000 | 1.000 |" in out
    with pytest.raises(BenchError):
        run_benchmark({}, Q, {})
