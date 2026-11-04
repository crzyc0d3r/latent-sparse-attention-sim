import unittest

import numpy as np

from lsa.attention import PositionBlockIndexer, full_attention, sparse_attention, top_k_keys
from lsa.benchmark import Scenario, evaluate, make_context
from lsa.index import LatentIndex, kmeans


class TestKMeans(unittest.TestCase):
    def test_separates_two_obvious_clusters(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((20, 8)) + 10
        b = rng.standard_normal((20, 8)) - 10
        x = np.concatenate([a, b]).astype(np.float32)
        c, labels = kmeans(x, 2)
        self.assertEqual(len(set(labels[:20])), 1)
        self.assertEqual(len(set(labels[20:])), 1)
        self.assertNotEqual(labels[0], labels[-1])
        self.assertEqual(c.shape, (2, 8))


class TestIndexBuilding(unittest.TestCase):
    def keys(self, n=2048, d=32, seed=1):
        return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)

    def test_incremental_append_matches_batch_append(self):
        K = self.keys()
        a = LatentIndex(32, d_index=16, block_size=256, seed=0)
        a.append(K)
        b = LatentIndex(32, d_index=16, block_size=256, seed=0)
        for chunk in np.array_split(K, 13):
            b.append(chunk)
        self.assertEqual(len(a.blocks), len(b.blocks), 8)
        for x, y in zip(a.blocks, b.blocks):
            self.assertTrue(np.allclose(x.centroids, y.centroids, atol=1e-5))

    def test_finished_blocks_are_never_rebuilt(self):
        K = self.keys()
        ix = LatentIndex(32, d_index=16, block_size=256, seed=0)
        ix.append(K[:300])
        first = ix.blocks[0].centroids.copy()
        self.assertEqual(len(ix.tail_indices()), 44)
        ix.append(K[300:])
        self.assertTrue(np.array_equal(first, ix.blocks[0].centroids))
        self.assertEqual(len(ix.tail_indices()), 0)
        self.assertEqual(ix.n_keys, 2048)

    def test_bucket_members_cover_every_key_exactly_once(self):
        K = self.keys(n=1024)
        ix = LatentIndex(32, d_index=16, block_size=512, bucket_size=2, seed=0)
        ix.append(K)
        all_members = np.concatenate([m for b in ix.blocks for m in b.members])
        self.assertEqual(sorted(all_members.tolist()), list(range(1024)))
        self.assertEqual(ix.n_buckets, 2 * (128 // 2))
        self.assertEqual(ix.n_super, 2 * (64 // 8))

    def test_fit_must_run_before_building(self):
        K = self.keys(n=512)
        ix = LatentIndex(32, d_index=16, block_size=256)
        ix.append(K)
        with self.assertRaises(RuntimeError):
            ix.fit(K)
        fresh = LatentIndex(32, d_index=16, block_size=256)
        fresh.fit(K)
        self.assertTrue(fresh.fitted)
        self.assertEqual(fresh.proj.shape, (32, 16))


class TestSelection(unittest.TestCase):
    def test_selection_always_includes_sink_recent_and_tail(self):
        K = np.random.default_rng(2).standard_normal((1100, 32)).astype(np.float32)
        ix = LatentIndex(32, d_index=16, block_size=512, seed=0)
        ix.append(K)
        sel = ix.select(K[5], top_buckets=4, key_budget=16, n_sink=4, recent=64)
        chosen = set(sel.indices.tolist())
        self.assertTrue({0, 1, 2, 3}.issubset(chosen))               # sink
        self.assertTrue(set(range(1100 - 64, 1100)).issubset(chosen))  # recent
        self.assertTrue(set(range(1024, 1100)).issubset(chosen))      # unfinished tail
        self.assertLessEqual(sel.keys_expanded, 16)
        self.assertEqual(sel.centroids_scored, ix.n_buckets)

    def test_two_level_scan_scores_fewer_centroids_than_flat(self):
        K = np.random.default_rng(3).standard_normal((8192, 32)).astype(np.float32)
        ix = LatentIndex(32, d_index=16, block_size=512, bucket_size=2, super_size=8, seed=0)
        ix.append(K)
        flat = ix.select(K[10], top_buckets=16, key_budget=128)
        hier = ix.select(K[10], top_buckets=16, key_budget=128, top_super=8)
        self.assertEqual(flat.centroids_scored, ix.n_buckets)
        # super-centroids plus the buckets inside the 8 chosen super-buckets
        # (k-means buckets are uneven, so the second term is approximate)
        self.assertGreater(hier.centroids_scored, ix.n_super)
        self.assertLess(hier.centroids_scored, ix.n_super + 8 * 8 * 2)
        self.assertLess(hier.centroids_scored, flat.centroids_scored)

    def test_sparse_attention_over_all_keys_equals_full_attention(self):
        rng = np.random.default_rng(4)
        K = rng.standard_normal((300, 16)).astype(np.float32)
        V = rng.standard_normal((300, 16)).astype(np.float32)
        q = rng.standard_normal(16).astype(np.float32)
        self.assertTrue(np.allclose(full_attention(q, K, V), sparse_attention(q, K, V, np.arange(300)), atol=1e-5))
        top = top_k_keys(q, K, 5)
        self.assertEqual(len(top), 5)
        self.assertTrue(np.all((K @ q)[top] >= np.sort(K @ q)[-5]))


class TestNeedleAmongUnrelatedKeys(unittest.TestCase):
    def test_latent_index_keeps_needles_that_position_blocks_average_away(self):
        sc = Scenario(T=4096, d_model=64, n_topics=16, n_queries=12, run=32, signal=8.0, seed=0)
        K, V, queries, needles = make_context(sc)
        ix = LatentIndex(64, d_index=32, block_size=512, bucket_size=2, seed=0)
        ix.fit(K[:2048])
        ix.append(K)
        pos = PositionBlockIndexer(K, block=64, key_budget=256, n_sink=4, recent=256)
        lsa_hits = pos_hits = 0
        for q, needle in zip(queries, needles):
            lsa_hits += needle in set(ix.select(q, top_buckets=32, key_budget=256, recent=256).indices.tolist())
            pos_hits += needle in set(pos.select(q).indices.tolist())
        self.assertGreater(lsa_hits, pos_hits)
        self.assertGreaterEqual(lsa_hits, 4)

    def test_evaluate_reports_every_indexer_and_cost_ordering(self):
        rep = evaluate(Scenario(T=2048, d_model=64, n_topics=8, n_queries=4, seed=1), key_budget=128,
                       top_buckets=16, recent=128, d_index=32, fit_keys=1024)
        names = [r["indexer"] for r in rep["results"]]
        self.assertEqual(names, ["full attention", "full-scan indexer", "pooled-key indexer",
                                 "position-block indexer", "latent sparse attention"])
        by = {r["indexer"]: r for r in rep["results"]}
        self.assertLess(by["latent sparse attention"]["mean_scores_per_query"],
                        by["pooled-key indexer"]["mean_scores_per_query"])
        self.assertLess(by["pooled-key indexer"]["mean_scores_per_query"],
                        by["full-scan indexer"]["mean_scores_per_query"])
        self.assertEqual(by["full attention"]["rel_output_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
