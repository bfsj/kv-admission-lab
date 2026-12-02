import importlib.util
import unittest
from collections import deque
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("nanovllm"), "optional nano-vLLM environment")
class ReplicaTests(unittest.TestCase):
    def test_router_and_allocator_agree_at_the_first_page_boundary(self):
        from nanovllm.engine.sequence import Sequence
        from experiments.replica_bench import GuardBlocks, PAGE, route_request
        prefix = [8] * PAGE
        config = SimpleNamespace(num_kvcache_blocks=4)
        lanes = [SimpleNamespace(block_manager=GuardBlocks(config, ()), running=[], waiting=[]) for _ in range(2)]
        cached = lanes[1].block_manager
        source = Sequence(prefix + [10])
        cached.allocate(source, 0)
        source.num_scheduled_tokens = len(source)
        cached.hash_blocks(source)
        cached.deallocate(source)
        key = cached.compute_hash(prefix)
        for prompt, expected in ((prefix,0), (prefix+[11],1)):
            self.assertEqual(cached.can_allocate(Sequence(prompt)), expected)
            for mode in ("affinity", "work"):
                self.assertEqual(route_request(mode, 0, [0,0], lanes, prefix, key, len(prompt)), expected)

    def test_affinity_breaks_near_ties_and_avoids_backlog(self):
        from experiments.replica_bench import destination
        self.assertEqual(destination("affinity", 0, [2, 3], [False, True]), 1)
        self.assertEqual(destination("affinity", 0, [2, 4], [False, True]), 0)
        self.assertEqual(destination("least", 0, [2, 3], [False, True]), 0)

    def test_guard_counts_pinned_prefix_only_once(self):
        from nanovllm.engine.sequence import Sequence
        from experiments.replica_bench import GuardBlocks, PAGE
        running = deque()
        bm = GuardBlocks(SimpleNamespace(num_kvcache_blocks=4), running)
        first = Sequence([8] * PAGE + [7] * PAGE)
        bm.allocate(first, 0)
        first.num_scheduled_tokens = 2 * PAGE
        bm.hash_blocks(first)
        first.append_token(9)
        running.append(first)
        matching = Sequence([8] * PAGE + [1])
        cold = Sequence([2] * PAGE + [1])
        self.assertEqual(bm.can_allocate(matching), 1)
        self.assertEqual(bm.can_allocate(cold), -1)
