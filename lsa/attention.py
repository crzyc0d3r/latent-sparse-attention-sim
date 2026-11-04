"""Exact attention, sparse attention over a selected key set, and two
baseline indexers that select keys by *position* rather than by meaning.

All indexers expose ``select(query) -> Selection`` so the benchmark can swap
them. The "cost" of an indexer is the number of score operations it performs
per query before the exact attention kernel runs.
"""
from __future__ import annotations

import numpy as np

from .index import Selection


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def full_attention(q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Exact single-query attention over every key. O(T) per query, O(T^2) prefill."""
    scale = 1.0 / np.sqrt(K.shape[1])
    w = softmax((K @ q) * scale)
    return w @ V


def sparse_attention(q: np.ndarray, K: np.ndarray, V: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Exact attention restricted to the selected keys. The kernel is unchanged;
    only the key set shrinks."""
    if len(idx) == 0:
        return np.zeros(V.shape[1], dtype=V.dtype)
    scale = 1.0 / np.sqrt(K.shape[1])
    w = softmax((K[idx] @ q) * scale)
    return w @ V[idx]


def top_k_keys(q: np.ndarray, K: np.ndarray, k: int) -> np.ndarray:
    """Ground truth: the k keys with the highest exact scores."""
    s = K @ q
    k = min(k, len(s))
    return np.argpartition(-s, k - 1)[:k]


class FullIndexer:
    """Scores every key (what a 'lightning indexer' does): O(T) per query."""
    name = "full-scan indexer"

    def __init__(self, K: np.ndarray, key_budget: int = 256, n_sink: int = 4, recent: int = 512):
        self.K, self.key_budget, self.n_sink, self.recent = K, key_budget, n_sink, recent

    def select(self, q: np.ndarray) -> Selection:
        s = self.K @ q
        k = min(self.key_budget, len(s))
        top = np.argpartition(-s, k - 1)[:k]
        idx = _with_sink_recent(top, len(self.K), self.n_sink, self.recent)
        return Selection(idx, centroids_scored=len(self.K), keys_expanded=k, buckets_kept=k)


class PooledKeyIndexer:
    """Pools every ``pool`` consecutive keys into one and scores all pooled
    keys. Cheaper than a full scan by the pool factor but still O(T)."""
    name = "pooled-key indexer"

    def __init__(self, K: np.ndarray, pool: int = 4, key_budget: int = 256, n_sink: int = 4, recent: int = 512):
        self.K, self.pool, self.key_budget, self.n_sink, self.recent = K, pool, key_budget, n_sink, recent
        n = (len(K) // pool) * pool
        self.pooled = K[:n].reshape(-1, pool, K.shape[1]).mean(1)

    def select(self, q: np.ndarray) -> Selection:
        s = self.pooled @ q
        n_groups = max(1, self.key_budget // self.pool)
        n_groups = min(n_groups, len(s))
        top = np.argpartition(-s, n_groups - 1)[:n_groups]
        keys = (top[:, None] * self.pool + np.arange(self.pool)[None, :]).ravel()
        idx = _with_sink_recent(keys, len(self.K), self.n_sink, self.recent)
        return Selection(idx, centroids_scored=len(s), keys_expanded=len(keys), buckets_kept=n_groups)


class PositionBlockIndexer:
    """Scores the mean of each contiguous block of ``block`` keys and expands
    the best blocks. Groups keys by position, so one relevant key sitting
    among unrelated neighbours can be averaged away."""
    name = "position-block indexer"

    def __init__(self, K: np.ndarray, block: int = 64, key_budget: int = 256, n_sink: int = 4, recent: int = 512):
        self.K, self.block, self.key_budget, self.n_sink, self.recent = K, block, key_budget, n_sink, recent
        n = (len(K) // block) * block
        self.block_means = K[:n].reshape(-1, block, K.shape[1]).mean(1)

    def select(self, q: np.ndarray) -> Selection:
        s = self.block_means @ q
        n_blocks = max(1, self.key_budget // self.block)
        n_blocks = min(n_blocks, len(s))
        top = np.argpartition(-s, n_blocks - 1)[:n_blocks]
        keys = (top[:, None] * self.block + np.arange(self.block)[None, :]).ravel()
        idx = _with_sink_recent(keys, len(self.K), self.n_sink, self.recent)
        return Selection(idx, centroids_scored=len(s), keys_expanded=len(keys), buckets_kept=n_blocks)


def _with_sink_recent(keys: np.ndarray, total: int, n_sink: int, recent: int) -> np.ndarray:
    sink = np.arange(min(n_sink, total))
    rec = np.arange(max(0, total - recent), total)
    return np.unique(np.concatenate([keys, sink, rec])).astype(np.int64)
