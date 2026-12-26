# Project record

## Objective

Provide a reproducible, dependency-light benchmark for choosing embedding and reranker combinations for retrieval, reporting recall@1, recall@5, nDCG@10, latency and cost.

## Scope

- In scope: the public API documented in [README.md](../README.md): embedder and reranker protocols, a deterministic hashing embedder, a BM25-style reranker, recall and nDCG metrics, a seeded benchmark runner, recorded and provider adapters, JSON dataset loading, a Markdown table writer and a CLI that can write a PNG chart.
- Out of scope: calling live models or remote services from the library or its tests; shipping a committed dataset snapshot; learned or neural embedders; runtime dependencies beyond numpy and the optional matplotlib chart.

## Timeline

| Date | Event |
|---|---|
| 2026 | Repository created from the factory utility template. |

## Effort metrics

Measured values only; a value that has not been measured stays "pending measurement".

| Metric | Value |
|---|---|
| Tokens (input / output) | 205363 / 22031 |
| Hours (human) | pending measurement |
| Cost (USD) | 0.1853 |

## Factory run u1408 (measured from API usage)

| Date (UTC) | Phase | Model | Batch | Input | Output | Cache write | Cache read | Cost (USD) |
|---|---|---|---|---|---|---|---|---|
| 2026-12-15 | generation | claude-sonnet-5-5 | yes | 999 | 4578 | 5231 | 0 | 0.0344 |
| 2026-12-15 | audit | claude-sonnet-5-5 | yes | 6 | 771 | 5564 | 5394 | 0.0153 |
| 2026-12-15 | fix-1 | claude-sonnet-5-5 | yes | 16 | 11997 | 17055 | 70127 | 0.0976 |
| 2026-12-15 | docs | claude-haiku-5-5 | yes | 128821 | 4685 | 0 | 0 | 0.0381 |

Total: $0.1853. Prices: Anthropic list prices. Providers serve the current version of each model id, so the date tells which version answered; versions, launch stages and price sources per line are in the factory's model register (docs/MODELS.md).

### Run summary

| Field | Value |
|---|---|
| Configuration | config-2 |
| Generation model | claude-sonnet-5-5 |
| Generation effort | low |
| Fix rounds | 1 |
| Elapsed (queue to ready) | 240.4 min |

| Round | Gate results |
|---|---|
| 0 | lint ok, format ok, types ok, security ok, semgrep ok, conformance ok, tests ok, docs ok, secrets ok, audit ok, osv ok |
| 1 | lint ok, format ok, types ok, security ok, semgrep ok, conformance ok, tests ok, docs ok, secrets ok, audit ok, osv ok |
