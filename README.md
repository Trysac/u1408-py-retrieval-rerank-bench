# py-retrieval-rerank-bench

[![PyPI version](https://img.shields.io/pypi/v/trysac-py-retrieval-rerank-bench)](https://pypi.org/project/trysac-py-retrieval-rerank-bench/)
[![License: MIT](https://img.shields.io/pypi/l/trysac-py-retrieval-rerank-bench)](LICENSE)
[![CI](https://github.com/Trysac/u1408-py-retrieval-rerank-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Trysac/u1408-py-retrieval-rerank-bench/actions/workflows/ci.yml)

Reproducible benchmark of embeddings and rerankers for retrieval: recall@k, nDCG, latency and cost on public datasets

## Problem

Choosing an embedding model and a reranker for RAG is usually done by feel. This library runs several embedding and reranker combinations over a small labelled dataset with fixed seeds and reports recall@1, recall@5, nDCG@10, latency and cost per combination. Without it, a team compares retrieval setups by ad-hoc scripts that are hard to reproduce.

## Install

```sh
pip install trysac-py-retrieval-rerank-bench
# or
uv add trysac-py-retrieval-rerank-bench
```

Requires Python 3.10 or newer. Runtime dependencies: numpy (matplotlib is only needed by the CLI chart).

## Usage

```python
from py_retrieval_rerank_bench import HashingEmbedder, Bm25Reranker, run_benchmark, to_markdown

docs = {"a": "cats purr", "b": "dogs bark"}
queries = {"q": ("cats", {"a"})}
combos = {"hash+bm25": (HashingEmbedder(), Bm25Reranker())}
print(to_markdown(run_benchmark(docs, queries, combos)))
```

## Public API

- `Embedder` / `Reranker`: protocols (`embed(texts) -> ndarray`, `score(query, docs) -> list[float]`).
- `HashingEmbedder(dim=256, seed=0)`: deterministic bag-of-words hashing embedder, L2-normalised rows.
- `Bm25Reranker(k1=1.5, b=0.75)`: BM25-style lexical scores over the candidate set.
- `recall_at_k(ranked, relevant, k)`, `ndcg_at_k(ranked, relevant, k)`: binary relevance; return 0.0 when there are no relevant ids; raise `BenchError` (`bad_k`) when k <= 0.
- `run_benchmark(docs, queries, combos, clock=time.perf_counter, price_per_1k_tokens=0.0)`: returns a list of `Result`. Raises `BenchError` (`empty_input`) for empty docs or queries.
- `RecordedEmbedder`, `RecordedReranker`: replay recorded vectors or scores; raise `BenchError` (`no_recording`) for unknown text.
- `ProviderEmbedder`, `ProviderReranker`: wrap a caller-supplied function.
- `load_dataset(path)`: reads a JSON file with `docs` and `queries` maps.
- `to_markdown(results, seed=None)`: renders a Markdown table.
- CLI `retrieval-bench DATASET --table results.md --chart results.png --seed 0`: runs the `hash` and `hash+bm25` combinations.

Limits: texts longer than 100,000 characters raise `BenchError` (`text_too_large`). `BenchError` messages are truncated to 200 characters.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) and [decisions](docs/decisions/)
- [Testing](docs/TESTING.md) and [security](docs/SECURITY.md)
- [Project record](docs/PROJECT.md) and [stack](docs/STACK.md)
- [Changelog](CHANGELOG.md) and [contributing guide](CONTRIBUTING.md)

## License

[MIT](LICENSE) (c) 2026 Miguel Gomez
