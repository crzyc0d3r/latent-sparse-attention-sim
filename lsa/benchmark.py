"""Compare key-selection strategies on a synthetic long context.

Keys are drawn from a set of *topics* and placed in the sequence in shuffled
order, so that semantically related keys are scattered across positions.
For each query we plant a single "needle" key that is strongly relevant to
the query among unrelated neighbours. A position-based indexer averages that
needle away; a latent (meaning-based) index keeps it in its own bucket.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from .attention import (FullIndexer, PooledKeyIndexer, PositionBlockIndexer, full_attention,
                        sparse_attention, top_k_keys)
from .index import LatentIndex


@dataclass
class Scenario:
    T: int = 16384
    d_model: int = 128
    n_topics: int = 64
    n_queries: int = 32
    run: int = 32              # keys arrive in runs of this many same-topic keys
                               # (1 = fully shuffled, T/n_topics = one run per topic)
    signal: float = 8.0        # topic signal strength; larger = more peaked attention
    seed: int = 0


def make_context(sc: Scenario):
    rng = np.random.default_rng(sc.seed)
    topics = rng.standard_normal((sc.n_topics, sc.d_model)).astype(np.float32)
    topics /= np.linalg.norm(topics, axis=1, keepdims=True)
    run = max(1, min(sc.run, sc.T))
    n_runs = int(np.ceil(sc.T / run))
    assign = np.repeat(rng.integers(0, sc.n_topics, n_runs), run)[:sc.T]
    s = sc.signal
    K = s * topics[assign] + 1.0 * rng.standard_normal((sc.T, sc.d_model)).astype(np.float32)
    V = rng.standard_normal((sc.T, sc.d_model)).astype(np.float32)
    queries, needles = [], []
    used = set()
    for _ in range(sc.n_queries):
        t = int(rng.integers(0, sc.n_topics))
        q = s * topics[t] + 0.3 * rng.standard_normal(sc.d_model).astype(np.float32)
        # plant a needle: one key strongly aligned with the query, dropped at a
        # random position among keys of other topics (outside sink/recent).
        while True:
            pos = int(rng.integers(8, sc.T - 600))
            if pos not in used and assign[pos] != t:
                break
        used.add(pos)
        K[pos] = 1.5 * s * topics[t] + 0.3 * rng.standard_normal(sc.d_model)
        queries.append(q.astype(np.float32))
        needles.append(pos)
    return K.astype(np.float32), V, queries, needles


@dataclass
class IndexerResult:
    indexer: str
    recall_at_k: float
    needle_hit_rate: float
    rel_output_error: float
    mean_keys_attended: float
    mean_scores_per_query: float
    build_seconds: float
    mean_select_ms: float


def evaluate(sc: Scenario, key_budget: int = 512, top_buckets: int = 64, recent: int = 512,
             n_sink: int = 4, k_truth: int = 32, d_index: int = 64, pool: int = 4,
             block_size: int = 512, bucket_size: int = 2, super_size: int = 8,
             top_super: Optional[int] = None, fit_keys: int = 4096) -> Dict:
    """``fit_keys`` leading keys calibrate the index projection (PCA); 0 keeps
    the random projection. ``top_super=None`` scores every bucket (flat)."""
    K, V, queries, needles = make_context(sc)

    t0 = time.perf_counter()
    lsa = LatentIndex(sc.d_model, d_index=d_index, pool=pool, block_size=block_size,
                      bucket_size=bucket_size, super_size=super_size, seed=sc.seed)
    if fit_keys > 0:
        lsa.fit(K[:fit_keys])
    lsa.append(K)
    lsa_build = time.perf_counter() - t0

    indexers = [
        ("full attention", None, 0.0),
        (FullIndexer.name, FullIndexer(K, key_budget, n_sink, recent), 0.0),
        (PooledKeyIndexer.name, PooledKeyIndexer(K, pool, key_budget, n_sink, recent), 0.0),
        (PositionBlockIndexer.name, PositionBlockIndexer(K, 64, key_budget, n_sink, recent), 0.0),
        ("latent sparse attention", lsa, lsa_build),
    ]
    results: List[IndexerResult] = []
    for name, ix, build in indexers:
        recalls, hits, errs, attended, scores, sel_ms = [], [], [], [], [], []
        for q, needle in zip(queries, needles):
            ref = full_attention(q, K, V)
            truth = set(top_k_keys(q, K, k_truth).tolist())
            t1 = time.perf_counter()
            if ix is None:
                idx = np.arange(len(K))
                n_scores = len(K)
                out = ref
            else:
                sel = ix.select(q, top_buckets=top_buckets, key_budget=key_budget, n_sink=n_sink,
                                recent=recent, top_super=top_super) if isinstance(ix, LatentIndex) else ix.select(q)
                idx = sel.indices
                n_scores = sel.centroids_scored + len(idx)
                out = sparse_attention(q, K, V, idx)
            sel_ms.append(1000 * (time.perf_counter() - t1))
            chosen = set(idx.tolist())
            recalls.append(len(truth & chosen) / len(truth))
            hits.append(float(needle in chosen))
            errs.append(float(np.linalg.norm(out - ref) / (np.linalg.norm(ref) + 1e-9)))
            attended.append(len(idx))
            scores.append(n_scores)
        results.append(IndexerResult(name, float(np.mean(recalls)), float(np.mean(hits)),
                                     float(np.mean(errs)), float(np.mean(attended)),
                                     float(np.mean(scores)), build, float(np.mean(sel_ms))))
    return {"scenario": asdict(sc), "key_budget": key_budget, "top_buckets": top_buckets,
            "recent": recent, "n_sink": n_sink, "k_truth": k_truth,
            "lsa": {"buckets": lsa.n_buckets, "super_buckets": lsa.n_super, "blocks": len(lsa.blocks),
                    "d_index": d_index, "pool": pool, "block_size": block_size, "bucket_size": bucket_size,
                    "super_size": super_size, "top_super": top_super,
                    "projection": "pca-fitted" if lsa.fitted else "random", "fit_keys": fit_keys},
            "results": [asdict(r) for r in results]}


def format_report(rep: Dict) -> str:
    sc = rep["scenario"]
    lines = [f"T={sc['T']:,} keys, d_model={sc['d_model']}, {sc['n_topics']} topics in runs of {sc['run']}, "
             f"{sc['n_queries']} queries; key budget {rep['key_budget']}, recent {rep['recent']}, "
             f"sink {rep['n_sink']}; truth = exact top-{rep['k_truth']} keys",
             f"LSA index: {rep['lsa']['blocks']} blocks x ~{rep['lsa']['buckets'] // max(1, rep['lsa']['blocks'])} buckets "
             f"= {rep['lsa']['buckets']} bucket centroids under {rep['lsa']['super_buckets']} super-centroids "
             f"(pool {rep['lsa']['pool']}, bucket ~{rep['lsa']['bucket_size']} latents = "
             f"{rep['lsa']['bucket_size'] * rep['lsa']['pool']} keys, {rep['lsa']['super_size']} buckets per super-bucket, "
             f"{'flat scan of all buckets' if rep['lsa']['top_super'] is None else 'top ' + str(rep['lsa']['top_super']) + ' super-buckets scanned'}, "
             f"d_index {rep['lsa']['d_index']}, "
             f"{rep['lsa']['projection']} projection)",
             "",
             f"{'indexer':<26}{'recall@k':>10}{'needle hit':>12}{'rel err':>9}{'keys attended':>15}"
             f"{'scores/query':>14}{'select ms':>11}",
             "-" * 97]
    for r in rep["results"]:
        lines.append(f"{r['indexer']:<26}{r['recall_at_k']:>10.3f}{r['needle_hit_rate']:>12.2f}"
                     f"{r['rel_output_error']:>9.3f}{r['mean_keys_attended']:>15,.0f}"
                     f"{r['mean_scores_per_query']:>14,.0f}{r['mean_select_ms']:>11.2f}")
    lines.append("")
    lines.append("scores/query = indexer score operations + keys passed to the exact kernel. "
                 "Full attention scores all T keys; a pooled-key indexer still scores T/pool; "
                 "the latent index scores only bucket centroids.")
    return "\n".join(lines)
