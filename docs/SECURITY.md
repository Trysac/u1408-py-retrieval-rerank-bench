# Security notes

## Threat model

`trysac-py-retrieval-rerank-bench` is a library with no network access. Its only I/O is reading a JSON dataset (`load_dataset`), and writing a Markdown table and an optional PNG chart from the CLI.

Defended:

- **Untrusted text input**: texts longer than 100,000 characters are rejected with `BenchError` (`text_too_large`). Tokenisation is a regular expression over lower-cased text with no evaluation of input.
- **Invalid parameters**: non-positive `dim` and `k` raise `BenchError`.
- **Error message size**: `BenchError` truncates messages to 200 characters.
- **Deserialisation**: `json.load` is used; no pickle or eval is used.

Not defended:

- **Resource use**: no limit on the number of documents or queries; `run_benchmark` and `Bm25Reranker` scale with the corpus size and can use significant CPU and memory on large inputs.
- **Provider adapters**: `ProviderEmbedder` and `ProviderReranker` execute the caller-supplied function as given; the library does not validate its output beyond numpy conversion.
- **Dataset provenance**: the library does not verify the integrity of dataset files it is given.
- **Output paths**: the CLI writes to the paths it receives without sandboxing.

## Supply chain

Runtime dependencies are numpy and, for the chart only, matplotlib. Dependabot runs weekly, GitHub Actions are pinned to major versions, and workflow permissions are minimal. `gitleaks` runs in the local gates and in CI; `.env` files are git-ignored.

## Publishing

Releases are published to PyPI with trusted publishing (OIDC) when available, never with a long-lived token stored in the repository.

To report a vulnerability, see [SECURITY.md](../SECURITY.md).
