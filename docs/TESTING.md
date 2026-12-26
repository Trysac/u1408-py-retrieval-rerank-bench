# Testing

## Running

```sh
uv run pytest --cov=py_retrieval_rerank_bench   # tests with coverage report
uv run python scripts/check.py      # every gate, as CI and the factory run it
```

## Test files

- `tests/test_py_retrieval_rerank_bench.py`: `recall_at_k` and `ndcg_at_k` against hand-computed values and the `bad_k` error; `HashingEmbedder` determinism, zero row for empty text, `bad_dim` and `text_too_large`; `Bm25Reranker` ordering and empty input; `run_benchmark` with a fixed clock, checking that two runs give identical Markdown and that empty input raises `empty_input`.
- `tests/test_providers.py`: `RecordedEmbedder` and `RecordedReranker` replay and `no_recording` errors; `to_markdown` seed line; `load_dataset` on a temporary JSON file; the CLI `main` writing the table and a PNG chart (the chart test is skipped when matplotlib is not installed).

## Policy

- Branch coverage of `src/py_retrieval_rerank_bench` must stay at or above 80 %; the gate fails below it.
- Tests exercise the public API (`import py_retrieval_rerank_bench`) and assert return values, raised exceptions and their messages.
- Each bug fix starts with a failing test that reproduces it.
- Tests are deterministic: no network, no wall clock (the clock is injected), no dependence on test order.

## Layout

`tests/test_<module>.py` mirrors each public module. Shared fixtures go in `tests/conftest.py` when one is needed.
