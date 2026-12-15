"""Reproducible retrieval benchmark: embedders, rerankers, metrics."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

__all__ = [
    "BenchError",
    "Bm25Reranker",
    "Embedder",
    "HashingEmbedder",
    "Reranker",
    "Result",
    "__version__",
    "ndcg_at_k",
    "recall_at_k",
    "run_benchmark",
    "to_markdown",
]

__version__ = "0.1.0"

MAX_TEXT = 100_000
_TOKEN = re.compile(r"[a-z0-9]+")


class BenchError(Exception):
    """Base error with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message[:200])
        self.code = code


def _tokens(text: str) -> list[str]:
    if len(text) > MAX_TEXT:
        raise BenchError("text_too_large", "text exceeds size limit")
    return _TOKEN.findall(text.lower())


class Embedder(Protocol):
    """Maps texts to row vectors."""

    def embed(self, texts: Sequence[str]) -> np.ndarray[Any, np.dtype[np.float64]]: ...


class Reranker(Protocol):
    """Scores documents for a query."""

    def score(self, query: str, docs: Sequence[str]) -> list[float]: ...


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder."""

    def __init__(self, dim: int = 256, seed: int = 0) -> None:
        if dim <= 0:
            raise BenchError("bad_dim", "dim must be positive")
        self.dim = dim
        self.seed = seed

    def embed(self, texts: Sequence[str]) -> np.ndarray[Any, np.dtype[np.float64]]:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for i, t in enumerate(texts):
            for tok in _tokens(t):
                h = hashlib.sha256(f"{self.seed}:{tok}".encode()).digest()
                out[i, int.from_bytes(h[:4], "big") % self.dim] += 1.0
            n = float(np.linalg.norm(out[i]))
            if n > 0:
                out[i] /= n
        return out


class Bm25Reranker:
    """BM25-style lexical reranker over the candidate set."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        toks = [_tokens(d) for d in docs]
        if not toks:
            return []
        avg = sum(len(t) for t in toks) / len(toks) or 1.0
        n = len(toks)
        scores = []
        for t in toks:
            s = 0.0
            for q in set(_tokens(query)):
                df = sum(1 for x in toks if q in x)
                if df == 0:
                    continue
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                tf = t.count(q)
                s += (
                    idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(t) / avg))
                )
            scores.append(s)
        return scores


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant ids found in the top k."""
    if k <= 0:
        raise BenchError("bad_k", "k must be positive")
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    if k <= 0:
        raise BenchError("bad_k", "k must be positive")
    if not relevant:
        return 0.0
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal


@dataclass(frozen=True)
class Result:
    """Metrics for one embedder/reranker combination."""

    name: str
    recall1: float
    recall5: float
    ndcg10: float
    latency_ms: float
    cost: float
    index_ms: float = 0.0


class RecordedEmbedder:
    """Replays recorded provider embeddings (text -> vector)."""

    def __init__(self, recorded: dict[str, list[float]]) -> None:
        self.recorded = recorded

    def embed(self, texts: Sequence[str]) -> np.ndarray[Any, np.dtype[np.float64]]:
        try:
            return np.array([self.recorded[t] for t in texts], dtype=np.float64)
        except KeyError as exc:
            raise BenchError("no_recording", "text not in recording") from exc


class RecordedReranker:
    """Replays recorded provider rerank scores (query, doc -> score)."""

    def __init__(self, recorded: dict[str, dict[str, float]]) -> None:
        self.recorded = recorded

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        try:
            return [self.recorded[query][d] for d in docs]
        except KeyError as exc:
            raise BenchError("no_recording", "query/doc not in recording") from exc


class ProviderEmbedder:
    """Adapter wrapping a real provider call: fn(texts) -> vectors."""

    def __init__(self, fn: Callable[[Sequence[str]], list[list[float]]]) -> None:
        self.fn = fn

    def embed(self, texts: Sequence[str]) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.array(self.fn(texts), dtype=np.float64)


class ProviderReranker:
    """Adapter wrapping a real provider call: fn(query, docs) -> scores."""

    def __init__(self, fn: Callable[[str, Sequence[str]], list[float]]) -> None:
        self.fn = fn

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        return list(self.fn(query, docs))


def load_dataset(path: str) -> tuple[dict[str, str], dict[str, tuple[str, set[str]]]]:
    """Load a JSON snapshot: {"docs": {id: text}, "queries": {id: [text, [ids]]}}."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    docs = {str(k): str(v) for k, v in data["docs"].items()}
    queries = {str(k): (str(v[0]), {str(x) for x in v[1]}) for k, v in data["queries"].items()}
    return docs, queries


def plot_chart(results: Sequence[Result], path: str) -> None:
    """Write a PNG bar chart of recall@1, recall@5 and nDCG@10."""
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")

    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.25
    xs = np.arange(len(results))
    ax.bar(xs - width, [r.recall1 for r in results], width, label="recall@1")
    ax.bar(xs, [r.recall5 for r in results], width, label="recall@5")
    ax.bar(xs + width, [r.ndcg10 for r in results], width, label="nDCG@10")
    ax.set_xticks(xs)
    ax.set_xticklabels([r.name for r in results])
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: run default combos on a dataset, write table and chart."""
    p = argparse.ArgumentParser(prog="retrieval-bench")
    p.add_argument("dataset")
    p.add_argument("--table", default="results.md")
    p.add_argument("--chart", default="results.png")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    docs, queries = load_dataset(a.dataset)
    combos: dict[str, tuple[Embedder, Reranker | None]] = {
        "hash": (HashingEmbedder(256, a.seed), None),
        "hash+bm25": (HashingEmbedder(256, a.seed), Bm25Reranker()),
    }
    res = run_benchmark(docs, queries, combos)
    with open(a.table, "w", encoding="utf-8") as f:
        f.write(to_markdown(res, seed=a.seed))
    plot_chart(res, a.chart)
    return 0


def run_benchmark(
    docs: dict[str, str],
    queries: dict[str, tuple[str, set[str]]],
    combos: dict[str, tuple[Embedder, Reranker | None]],
    clock: Callable[[], float] = time.perf_counter,
    price_per_1k_tokens: float = 0.0,
) -> list[Result]:
    """Run every combination; dense retrieval then optional rerank."""
    if not docs or not queries:
        raise BenchError("empty_input", "docs and queries must not be empty")
    ids = list(docs)
    texts = [docs[i] for i in ids]
    results = []
    for name, (emb, rer) in combos.items():
        t_idx = clock()
        matrix = emb.embed(texts)
        index_ms = (clock() - t_idx) * 1000
        tokens = sum(len(_tokens(t)) for t in texts)
        r1 = r5 = nd = lat = 0.0
        for q, rel in queries.values():
            tokens += len(_tokens(q))
            t0 = clock()
            qv = emb.embed([q])[0]
            sims = matrix @ qv
            order = sorted(range(len(ids)), key=lambda i: (-float(sims[i]), ids[i]))
            if rer is not None:
                sc = rer.score(q, [texts[i] for i in order])
                pos = sorted(range(len(order)), key=lambda j: (-sc[j], j))
                order = [order[j] for j in pos]
            lat += (clock() - t0) * 1000
            ranked = [ids[i] for i in order]
            r1 += recall_at_k(ranked, rel, 1)
            r5 += recall_at_k(ranked, rel, 5)
            nd += ndcg_at_k(ranked, rel, 10)
        n = len(queries)
        cost = tokens / 1000 * price_per_1k_tokens
        results.append(Result(name, r1 / n, r5 / n, nd / n, lat / n, cost, index_ms))
    return results


def to_markdown(results: Sequence[Result], seed: int | None = None) -> str:
    """Render results as a Markdown table."""
    lines = []
    if seed is not None:
        lines += [f"Seed: {seed}", ""]
    lines += [
        "| combination | recall@1 | recall@5 | nDCG@10 | latency ms | cost | index ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.recall1:.3f} | {r.recall5:.3f} | {r.ndcg10:.3f} "
            f"| {r.latency_ms:.3f} | {r.cost:.4f} | {r.index_ms:.3f} |"
        )
    return "\n".join(lines) + "\n"
