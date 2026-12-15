# Protocol-based embedders and rerankers with numpy

Status: accepted (generated, pending human review)

## Context

The benchmark must compare combinations deterministically offline.

## Decision

Use two small typing Protocols, a hashing embedder and a BM25 reranker built on numpy and the standard library, with an injected clock.

## Consequences

Runs are reproducible and offline. Real providers can be added by implementing the protocols. Chart output and recorded providers are still to do.
