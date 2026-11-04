"""Latent Sparse Attention indexer: cluster keys by *meaning* in a small
latent space, then let each query score bucket centroids instead of keys.

Pipeline for a stream of keys (one layer, one head):

1. Project every key into a low-dimensional index space (``d_index``, 64 by
   default). The real method *learns* this projection (by distillation or
   end-to-end). Here ``fit()`` derives it from a calibration sample of keys
   with PCA, which keeps the directions keys actually vary in and discards
   noise; without ``fit()`` a random Gaussian projection is used, which only
   preserves dot products approximately.
2. Pool every ``pool`` consecutive latents into one (4 -> 1).
3. Cut the pooled stream into blocks of ``block_size`` raw keys. Each finished
   block is clustered into buckets of about ``bucket_size`` latents with a few
   k-means iterations, and each bucket keeps a centroid. The bucket centroids
   of a block are clustered again into ``super_size``-bucket *super-buckets*
   (the second level of the hierarchy). Finished blocks are never rebuilt, so
   the index grows incrementally as context grows.
4. At query time: project the query, score the super-bucket centroids, keep
   the top ``top_super`` of them, score only the bucket centroids inside
   those, keep the top ``top_buckets`` buckets, expand them to their member
   keys up to ``key_budget`` keys, add ``n_sink`` sink tokens and the
   ``recent`` most recent keys, and run exact attention over that key set.

The indexer cost per query is therefore ``T / (pool * bucket_size *
super_size)`` super-centroid scores plus ``top_super * super_size`` bucket
scores, rather than ``T`` (full scan) or ``T / pool`` (a key-pooling indexer
that still scores every pooled key). This is cluster-based vector search
(coarse quantiser, then a shortlist) running inside attention.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


def kmeans(x: np.ndarray, k: int, iters: int = 6, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Plain k-means on rows of ``x``; returns (centroids [k,d], labels [n]).
    Initialisation is spread evenly through the block so it is deterministic.
    Empty clusters are re-seeded to the point farthest from its centroid."""
    n = len(x)
    k = max(1, min(k, n))
    init_idx = np.linspace(0, n - 1, k).round().astype(int)
    c = x[init_idx].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d2 = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None, :]
        labels = d2.argmin(1)
        for j in range(k):
            members = x[labels == j]
            if len(members):
                c[j] = members.mean(0)
            else:  # re-seed an empty bucket
                far = d2[np.arange(n), labels].argmax()
                c[j] = x[far]
                labels[far] = j
    return c, labels


@dataclass
class Block:
    start: int                     # index of the first raw key in this block
    n_keys: int
    centroids: np.ndarray          # [n_buckets, d_index]
    members: List[np.ndarray]      # per bucket: raw key indices (absolute)
    super_centroids: np.ndarray    # [n_super, d_index]
    super_members: List[np.ndarray]  # per super-bucket: block-local bucket ids


@dataclass
class Selection:
    indices: np.ndarray            # sorted unique raw key indices to attend to
    centroids_scored: int
    keys_expanded: int
    buckets_kept: int
    stats: Dict[str, int] = field(default_factory=dict)


class LatentIndex:
    def __init__(self, d_model: int, d_index: int = 64, pool: int = 4, block_size: int = 512,
                 bucket_size: int = 2, super_size: int = 8, kmeans_iters: int = 6,
                 seed: int = 0) -> None:
        if block_size % pool:
            raise ValueError("block_size must be a multiple of pool")
        rng = np.random.default_rng(seed)
        self.proj = (rng.standard_normal((d_model, d_index)) / np.sqrt(d_index)).astype(np.float32)
        self.fitted = False
        self.pool, self.block_size, self.bucket_size = pool, block_size, bucket_size
        self.super_size = super_size
        self.kmeans_iters = kmeans_iters
        self.blocks: List[Block] = []
        self._tail: List[np.ndarray] = []   # raw keys not yet in a finished block
        self._tail_n = 0
        self.n_keys = 0
        self._centroids: Optional[np.ndarray] = None   # cache of all bucket centroids
        self._bucket_owner: List[Tuple[int, int]] = []  # flat bucket id -> (block, bucket)
        self._bucket_offset: List[int] = []             # block -> first flat bucket id
        self._super: Optional[np.ndarray] = None        # cache of all super centroids
        self._super_owner: List[Tuple[int, int]] = []   # flat super id -> (block, super)

    # -- building -----------------------------------------------------------
    def fit(self, sample_keys: np.ndarray) -> None:
        """Replace the random projection with the top-``d_index`` principal
        directions of a key sample (a data-dependent stand-in for the learned
        index projection). Must be called before any block is built."""
        if self.blocks:
            raise RuntimeError("fit() must run before blocks are built; finished blocks are never rebuilt")
        x = np.asarray(sample_keys, dtype=np.float32)
        x = x - x.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        d = min(self.proj.shape[1], vt.shape[0])
        proj = np.zeros_like(self.proj)
        proj[:, :d] = vt[:d].T
        self.proj = proj
        self.fitted = True

    def project(self, x: np.ndarray) -> np.ndarray:
        return x.astype(np.float32) @ self.proj

    def append(self, keys: np.ndarray) -> int:
        """Append raw keys [n, d_model]; finishes as many blocks as possible.
        Returns the number of blocks built by this call."""
        keys = np.asarray(keys, dtype=np.float32)
        self._tail.append(keys)
        self._tail_n += len(keys)
        self.n_keys += len(keys)
        built = 0
        while self._tail_n >= self.block_size:
            buf = np.concatenate(self._tail, axis=0)
            block_keys, rest = buf[:self.block_size], buf[self.block_size:]
            self._build_block(block_keys)
            built += 1
            self._tail = [rest] if len(rest) else []
            self._tail_n = len(rest)
        return built

    def _build_block(self, block_keys: np.ndarray) -> None:
        start = sum(b.n_keys for b in self.blocks)
        lat = self.project(block_keys)                              # [B, d_index]
        pooled = lat.reshape(-1, self.pool, lat.shape[1]).mean(1)   # [B/pool, d_index]
        n_buckets = max(1, len(pooled) // self.bucket_size)
        centroids, labels = kmeans(pooled, n_buckets, self.kmeans_iters)
        members = []
        for j in range(len(centroids)):
            pooled_ids = np.nonzero(labels == j)[0]
            raw = (pooled_ids[:, None] * self.pool + np.arange(self.pool)[None, :]).ravel()
            members.append(start + raw)
        n_super = max(1, len(centroids) // self.super_size)
        s_cent, s_labels = kmeans(centroids, n_super, self.kmeans_iters)
        s_members = [np.nonzero(s_labels == j)[0] for j in range(len(s_cent))]
        self.blocks.append(Block(start, len(block_keys), centroids.astype(np.float32), members,
                                 s_cent.astype(np.float32), s_members))
        self._centroids = None  # invalidate caches
        self._super = None

    # -- querying -----------------------------------------------------------
    @property
    def centroids(self) -> np.ndarray:
        if self._centroids is None:
            if self.blocks:
                self._centroids = np.concatenate([b.centroids for b in self.blocks], axis=0)
            else:
                self._centroids = np.zeros((0, self.proj.shape[1]), np.float32)
            self._bucket_owner = [(bi, j) for bi, b in enumerate(self.blocks) for j in range(len(b.centroids))]
            self._bucket_offset, off = [], 0
            for b in self.blocks:
                self._bucket_offset.append(off)
                off += len(b.centroids)
        return self._centroids

    @property
    def super_centroids(self) -> np.ndarray:
        if self._super is None:
            if self.blocks:
                self._super = np.concatenate([b.super_centroids for b in self.blocks], axis=0)
            else:
                self._super = np.zeros((0, self.proj.shape[1]), np.float32)
            self._super_owner = [(bi, j) for bi, b in enumerate(self.blocks) for j in range(len(b.super_centroids))]
        return self._super

    @property
    def n_buckets(self) -> int:
        return len(self.centroids)

    @property
    def n_super(self) -> int:
        return len(self.super_centroids)

    def tail_indices(self) -> np.ndarray:
        """Raw indices of keys not yet in a finished block (always attended)."""
        finished = sum(b.n_keys for b in self.blocks)
        return np.arange(finished, self.n_keys)

    def select(self, query: np.ndarray, top_buckets: int = 64, key_budget: int = 512,
               n_sink: int = 4, recent: int = 512, top_super: Optional[int] = None) -> Selection:
        """Flat mode (``top_super=None``) scores every bucket centroid. Giving
        ``top_super`` enables the second level: score super-centroids first and
        only descend into the best ones."""
        q_lat = self.project(query.reshape(1, -1))[0]
        cents = self.centroids
        picked: List[np.ndarray] = []
        kept = 0
        expanded = 0
        scored = 0
        if len(cents):
            if top_super is None:
                cand = np.arange(len(cents))
            else:
                sup = self.super_centroids
                s_scores = sup @ q_lat
                scored += len(sup)
                ks = min(top_super, len(s_scores))
                top_s = np.argpartition(-s_scores, ks - 1)[:ks]
                parts = []
                for flat_s in top_s:
                    bi, j = self._super_owner[flat_s]
                    parts.append(self._bucket_offset[bi] + self.blocks[bi].super_members[j])
                cand = np.concatenate(parts) if parts else np.zeros(0, np.int64)
            scores = cents[cand] @ q_lat
            scored += len(cand)
            k = min(top_buckets, len(scores))
            order = np.argpartition(-scores, k - 1)[:k]
            order = cand[order[np.argsort(-scores[order])]]
            for flat in order:
                bi, j = self._bucket_owner[flat]
                mem = self.blocks[bi].members[j]
                room = key_budget - expanded
                if room <= 0:
                    break
                mem = mem[:room]
                picked.append(mem)
                expanded += len(mem)
                kept += 1
        sink = np.arange(min(n_sink, self.n_keys))
        rec = np.arange(max(0, self.n_keys - recent), self.n_keys)
        parts = picked + [sink, rec, self.tail_indices()]
        idx = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
        return Selection(indices=idx.astype(np.int64), centroids_scored=int(scored),
                         keys_expanded=int(expanded), buckets_kept=int(kept),
                         stats={"attended": int(len(idx)), "total": int(self.n_keys)})
