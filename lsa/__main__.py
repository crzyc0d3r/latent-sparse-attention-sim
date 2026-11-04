"""CLI: ``python -m lsa bench [--tokens N] [--run RUN_LENGTH]``
and ``python -m lsa scaling`` for indexer cost versus context length."""
from __future__ import annotations

import argparse
import json
import sys

from .benchmark import Scenario, evaluate, format_report


def cmd_bench(a: argparse.Namespace) -> int:
    sc = Scenario(T=a.tokens, d_model=a.d_model, n_topics=a.topics, n_queries=a.queries,
                  run=a.run, signal=a.signal, seed=a.seed)
    rep = evaluate(sc, key_budget=a.key_budget, top_buckets=a.top_buckets, recent=a.recent,
                   pool=a.pool, block_size=a.block_size, bucket_size=a.bucket_size,
                   super_size=a.super_size, top_super=(a.top_super or None), fit_keys=a.fit_keys)
    if a.json:
        json.dump(rep, sys.stdout, indent=2)
        print()
    else:
        print(format_report(rep))
    return 0


def cmd_scaling(a: argparse.Namespace) -> int:
    """Indexer score operations per query as T grows: the term that stays
    O(T) for full/pooled scanning and shrinks by pool*bucket for LSA."""
    print(f"{'T':>10}{'full scan':>11}{'pooled /4':>11}{'LSA flat':>10}{'recall':>8}{'vs pooled':>11}"
          f"{'LSA 2-level':>13}{'recall':>8}{'vs pooled':>11}")
    for T in a.tokens_list:
        sc = Scenario(T=T, n_queries=8, seed=a.seed)
        row = [f"{T:>10,}"]
        for i, top_super in enumerate((None, a.top_super)):
            rep = evaluate(sc, key_budget=a.key_budget, recent=a.recent, pool=a.pool,
                           block_size=a.block_size, bucket_size=a.bucket_size,
                           super_size=a.super_size, top_super=top_super)
            by = {r["indexer"]: r for r in rep["results"]}
            pooled = by["pooled-key indexer"]["mean_scores_per_query"]
            lsa = by["latent sparse attention"]
            total = lsa["mean_scores_per_query"]
            if i == 0:
                row.append(f"{by['full-scan indexer']['mean_scores_per_query']:>11,.0f}{pooled:>11,.0f}")
            row.append(f"{total:>{10 if i == 0 else 13},.0f}{lsa['recall_at_k']:>8.3f}{pooled / total:>10.1f}x")
        print("".join(row))
    print("scores = indexer score operations + keys handed to the exact kernel, per query")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lsa")
    sub = p.add_subparsers(dest="cmd")
    b = sub.add_parser("bench", help="recall / needle / error / cost for each indexer")
    b.add_argument("--tokens", type=int, default=16384)
    b.add_argument("--d-model", type=int, default=128)
    b.add_argument("--topics", type=int, default=64)
    b.add_argument("--queries", type=int, default=32)
    b.add_argument("--run", type=int, default=32, help="same-topic run length (1 = shuffled)")
    b.add_argument("--signal", type=float, default=8.0)
    b.add_argument("--key-budget", type=int, default=512)
    b.add_argument("--top-buckets", type=int, default=64)
    b.add_argument("--recent", type=int, default=512)
    b.add_argument("--pool", type=int, default=4)
    b.add_argument("--block-size", type=int, default=512)
    b.add_argument("--bucket-size", type=int, default=2, help="latents per bucket")
    b.add_argument("--super-size", type=int, default=8, help="buckets per super-bucket")
    b.add_argument("--top-super", type=int, default=0, help="super-buckets scanned per query (0 = flat scan of all bucket centroids)")
    b.add_argument("--fit-keys", type=int, default=4096, help="leading keys used to fit the index projection (0 = random projection)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=cmd_bench)

    s = sub.add_parser("scaling", help="indexer cost versus context length")
    s.add_argument("--tokens-list", type=int, nargs="+", default=[4096, 16384, 65536])
    s.add_argument("--key-budget", type=int, default=512)
    s.add_argument("--recent", type=int, default=512)
    s.add_argument("--pool", type=int, default=4)
    s.add_argument("--block-size", type=int, default=512)
    s.add_argument("--bucket-size", type=int, default=2)
    s.add_argument("--super-size", type=int, default=8)
    s.add_argument("--top-super", type=int, default=32, help="super-buckets scanned in the 2-level column")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_scaling)

    a = p.parse_args(argv)
    if not a.cmd:
        p.print_help()
        return 1
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
