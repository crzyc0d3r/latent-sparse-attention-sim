# Latent Sparse Attention Simulator

A NumPy simulation of **Latent Sparse Attention (LSA)**: sparse attention whose key *indexer* clusters keys by meaning in a small latent space, so each query scores bucket centroids instead of scanning every key. The repo implements the index, the query-time selection, exact attention over the selected keys, and three baseline indexers (full scan, pooled keys, position blocks), then benchmarks them on a synthetic long context with planted "needle" keys.

## Why

Sparse attention reads only a handful of keys per query, but *something* still has to pick those keys. In most existing schemes that picker scores every key (or every pooled key, or every positional block), so it stays O(T) per query and O(T^2) for prefill. At very long contexts the indexer, not the attention kernel, becomes the bottleneck. Grouping keys by position has a second problem: one relevant key sitting among unrelated neighbours gets averaged away in the block summary.

LSA replaces the scan with cluster-based search, the same idea as an IVF index in vector search: project keys into an index space, pool, cluster each finished block into small buckets with centroids, and let a query score centroids first. The expanded keys are then handed to an *unchanged* exact attention kernel. This simulator lets you see both effects on numbers you can inspect: how many score operations each indexer performs per query, and whether it recovers the keys that matter.

## How it works

```mermaid
flowchart LR
    subgraph build["index build (once per finished 512-key block, never rebuilt)"]
        K[raw keys] --> P[project to 64-dim index space<br/>PCA-fitted or random]
        P --> Q[pool every 4 latents into 1]
        Q --> C[k-means into buckets of ~2 latents = 8 keys<br/>keep centroids]
        C --> S[cluster bucket centroids into super-buckets<br/>optional 2nd level]
    end
    subgraph query["query time"]
        q[query] --> qp[project] --> sc[score centroids<br/>flat: all buckets / 2-level: super then shortlist]
        sc --> top[top buckets -> member keys<br/>up to key budget]
        top --> U[union with 4 sink tokens, 512 recent keys, unfinished tail]
        U --> A[exact softmax attention over selected keys]
    end
    build -.-> sc
```

`LatentIndex.append()` consumes keys incrementally. Whenever 512 keys have accumulated it builds a block: project, pool 4 to 1, k-means the pooled latents into buckets of about two latents (eight raw keys), store centroids and member lists, and cluster those centroids once more into super-buckets. Keys that have not yet filled a block form a tail that is always attended. `select()` projects the query, scores centroids (all of them in flat mode, or super-centroids then the buckets they contain in two-level mode), keeps the best buckets, expands them to their member keys up to a key budget, adds sink and recent keys, and returns the index set together with an exact count of score operations.

The index projection stands in for the learned projection of the real method: `fit()` derives it by PCA from a calibration sample of keys (a data-dependent stand-in for distillation); without it a random Gaussian projection is used, which only approximately preserves dot products and noticeably lowers recall.

## Run

```bash
pip install -r requirements.txt
python -m lsa bench                       # 16k keys, topics in runs of 32, flat centroid scan
python -m lsa bench --run 1               # fully shuffled topics (hardest case for any pooling)
python -m lsa bench --top-super 32        # two-level search: super-centroids, then a shortlist
python -m lsa bench --fit-keys 0          # random instead of PCA-fitted projection
python -m lsa scaling --tokens-list 4096 16384 65536 262144
python -m unittest discover -s tests -v
```

Example `bench` output (seed 0):

```
T=16,384 keys, d_model=128, 64 topics in runs of 32, 32 queries; key budget 512, recent 512, sink 4; truth = exact top-32 keys
LSA index: 32 blocks x ~64 buckets = 2048 bucket centroids under 256 super-centroids (pool 4, bucket ~2 latents = 8 keys, ...)

indexer                     recall@k  needle hit  rel err  keys attended  scores/query  select ms
full attention                 1.000        1.00    0.000         16,384        16,384       0.01
full-scan indexer              1.000        1.00    0.211          1,015        17,399       1.03
pooled-key indexer             0.995        0.91    0.264          1,016         5,112       0.47
position-block indexer         0.889        0.03    0.696          1,014         1,270       0.32
latent sparse attention        0.974        0.47    0.454            982         3,030       0.56
```

Each query has one needle key planted among keys of other topics. The position-block indexer (64-key block means) almost never finds it (3%): the block summary averages the needle away. The latent index finds it 47% of the time while scoring 40% fewer centroids than the pooled-key indexer, and recovers 97% of the exact top-32 keys. A single key that shares its 4-key pooling group with three unrelated keys is still diluted by pooling, which is why the pooled-key scan (which scores every pooled key, no clustering) finds more needles at a higher cost.

Example `scaling` output, score operations per query (indexer scores + keys handed to the kernel):

```
         T  full scan  pooled /4  LSA flat  recall  vs pooled  LSA 2-level  recall  vs pooled
     4,096      5,067      1,998     1,461   0.977       1.4x        1,281   0.973       1.6x
    16,384     17,401      5,114     3,036   0.984       1.7x        1,480   0.969       3.5x
    65,536     66,556     17,406     9,194   0.695       1.9x        2,280   0.566       7.6x
   262,144    263,172     66,564    33,670   0.371       2.0x        5,251   0.301      12.7x
```

The flat scan still grows linearly in T (one score per bucket, i.e. T/8), so its advantage over a pooled scan is a constant factor. The two-level search scores T/64 super-centroids plus a fixed shortlist, so its cost grows much more slowly: 12.7x fewer operations than the pooled scan at 262k keys. Recall at a *fixed* bucket budget falls as the context grows, because the relevant keys are spread over more blocks; the real method uses budgets in the thousands of buckets at millions of tokens. Below a few hundred thousand keys the end-to-end gain is modest, which matches the published finding that LSA is roughly break-even under ~512k tokens and pays off at multi-million-token contexts.

One thing the indexer does not change is storage: finding the right keys gets cheaper, but the KV cache still grows linearly with context.

## Code map

| File | Responsibility |
|---|---|
| `lsa/index.py` | `kmeans`, `Block`, `Selection` and `LatentIndex`: PCA/random projection, incremental block building with pooling and two-level clustering, and query-time selection with exact score accounting. |
| `lsa/attention.py` | Exact `full_attention`, `sparse_attention` over a selected index set, ground-truth `top_k_keys`, and the baseline `FullIndexer`, `PooledKeyIndexer` and `PositionBlockIndexer` sharing the same `select()` contract. |
| `lsa/benchmark.py` | Synthetic topic-structured context with planted needles (`make_context`), `evaluate` running every indexer on identical queries, and the results table. |
| `lsa/__main__.py` | CLI with `bench` and `scaling` subcommands. |
| `tests/test_lsa.py` | k-means sanity; incremental = batch index build; finished blocks never rebuilt; every key in exactly one bucket; `fit()` ordering; sink/recent/tail always attended and key budget respected; two-level scan scores fewer centroids; sparse attention over all keys equals full attention; latent index beats position blocks on planted needles; indexer cost ordering. |
| `requirements.txt` | NumPy only. |

## Limits

- This is a single-head, single-layer simulation with synthetic Gaussian keys and values. It measures indexer cost in score operations and recall of exact top-k keys; it does not measure GPU kernel time, and it does not train or distill a model.
- The index projection is PCA on a calibration sample or a random projection, not a learned projection. Real LSA learns it, and the quality of the projection is most of what decides recall.
- Pooling four consecutive keys before clustering is positional, so a lone relevant key is diluted by up to 4x regardless of clustering; on real text, adjacent tokens are far more similar than the synthetic shuffled case.
- k-means uses a handful of iterations with evenly spaced initialisation; bucket sizes are approximate.

## References

- [Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention](https://arxiv.org/abs/2610.42147)
- [FAISS](https://github.com/facebookresearch/faiss), whose IVF indexes use the same coarse-quantiser-then-shortlist pattern
- [FlashAttention](https://github.com/Dao-AILab/flash-attention), the exact kernel that runs unchanged over the selected keys
