# Architecture

## Purpose

`trysac-py-retrieval-rerank-bench` is a small Python library that runs embedding and reranking combinations over a labelled retrieval dataset and reports recall@k, nDCG@k, latency and cost.

## Shape

```text
caller code --> py_retrieval_rerank_bench (public API in __init__.py)
                    |
                    +-- metrics, embedders, rerankers, recorded/provider adapters
                    +-- run_benchmark -> list[Result] -> to_markdown / plot_chart (CLI)
```

- **Public API**: the names listed in `__all__` of `src/py_retrieval_rerank_bench/__init__.py`. Anything else is internal.
- **Errors**: invalid input raises `BenchError`, which carries a stable `code` attribute (`bad_k`, `bad_dim`, `empty_input`, `text_too_large`, `no_recording`).
- **Side effects**: `load_dataset`, the CLI and `plot_chart` read or write files. `run_benchmark` itself is pure apart from the injected clock.
- **Dependencies**: numpy at runtime; matplotlib is imported lazily by `plot_chart`.

## Quality contract

The gates are defined in `scripts/check.py`; see [TESTING.md](TESTING.md).

## Decisions

Architecture decisions are recorded in [decisions/](decisions/) as numbered ADRs.
