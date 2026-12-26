from pathlib import Path

import pytest

from py_retrieval_rerank_bench import (
    BenchError,
    RecordedEmbedder,
    RecordedReranker,
    load_dataset,
    main,
    run_benchmark,
    to_markdown,
)


def test_recorded_providers() -> None:
    docs = {"a": "x", "b": "y"}
    queries = {"q": ("x", {"a"})}
    emb = RecordedEmbedder({"x": [1.0, 0.0], "y": [0.0, 1.0]})
    rer = RecordedReranker({"x": {"x": 1.0, "y": 0.0}})
    res = run_benchmark(docs, queries, {"rec": (emb, rer)}, price_per_1k_tokens=1.0)
    assert res[0].recall1 == 1.0
    assert "Seed: 7" in to_markdown(res, seed=7)
    with pytest.raises(BenchError):
        emb.embed(["zzz"])
    with pytest.raises(BenchError):
        rer.score("zzz", ["x"])


def test_dataset_and_cli(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    data = tmp_path / "d.json"
    data.write_text(
        '{"docs": {"d1": "cats purr", "d2": "dogs bark", "d3": "stocks fell"},'
        ' "queries": {"q1": ["cats", ["d1"]]}}'
    )
    docs, queries = load_dataset(str(data))
    assert len(docs) == 3
    assert queries["q1"][1] == {"d1"}
    table = tmp_path / "t.md"
    chart = tmp_path / "c.png"
    rc = main([str(data), "--table", str(table), "--chart", str(chart)])
    assert rc == 0
    assert "hash+bm25" in table.read_text()
    assert chart.read_bytes()[:4] == b"\x89PNG"
