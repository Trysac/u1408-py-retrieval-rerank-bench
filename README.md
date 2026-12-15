# py-retrieval-rerank-bench

[![PyPI version](https://img.shields.io/pypi/v/trysac-py-retrieval-rerank-bench)](https://pypi.org/project/trysac-py-retrieval-rerank-bench/)
[![License: MIT](https://img.shields.io/pypi/l/trysac-py-retrieval-rerank-bench)](LICENSE)
[![CI](https://github.com/Trysac/u1408-py-retrieval-rerank-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Trysac/u1408-py-retrieval-rerank-bench/actions/workflows/ci.yml)

Reproducible benchmark of embeddings and rerankers for retrieval: recall@k, nDCG, latency and cost on public datasets

## Problem

Describe in two or three sentences the concrete problem this utility solves, who hits it, and what
they do today without it. Replace this paragraph when the first real feature lands.

## Install

```sh
pip install trysac-py-retrieval-rerank-bench
# or
uv add trysac-py-retrieval-rerank-bench
```

Requires Python 3.10 or newer. No runtime dependencies.

## Usage

```python
import py_retrieval_rerank_bench

# normalize() trims surrounding whitespace and lower-cases the text.
print(py_retrieval_rerank_bench.normalize("  Hello World "))  # -> "hello world"

# Blank input is rejected explicitly instead of returning an empty string.
try:
    py_retrieval_rerank_bench.normalize("   ")
except ValueError as exc:
    print(f"rejected: {exc}")
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md) and [decisions](docs/decisions/)
- [Testing](docs/TESTING.md) and [security](docs/SECURITY.md)
- [Project record](docs/PROJECT.md) and [stack](docs/STACK.md)
- [Changelog](CHANGELOG.md) and [contributing guide](CONTRIBUTING.md)

## License

[MIT](LICENSE) (c) 2026 Miguel Gomez
