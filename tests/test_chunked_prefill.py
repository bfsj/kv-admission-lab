"""CPU checks with the benchmark's pinned nano-vLLM scheduler and KV pages."""

import importlib.util
import pickle
import unittest
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("nanovllm"), "requires the pinned nano-vLLM environment")
class ChunkedPrefillTests(unittest.TestCase):
    def make_scheduler(self, budget, pages=4, guarded=False):
        from experiments.replica_bench import MeasuredScheduler
        config = SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=1024, eos=-1,
                                 kvcache_block_size=256, num_kvcache_blocks=pages)
        return MeasuredScheduler(config, guarded, chunk_budget=budget)

    def add(self, scheduler, ids, outputs):
        from nanovllm.engine.sequence import Sequence
        from nanovllm.sampling_params import SamplingParams
        seq = Sequence(ids, SamplingParams(max_tokens=outputs))
        seq.arrival = monotonic()
        scheduler.add(seq)
        return seq

    def test_decode_and_partial_prefill_share_one_step(self):
        for guarded in (False, True):
            with self.subTest(guarded=guarded):
                scheduler = self.make_scheduler(4, guarded=guarded)
                decoding = self.add(scheduler, [10, 20], 3)
                batch, prefill = scheduler.schedule()
                scheduler.postprocess(batch, [31], prefill)
                arriving = self.add(scheduler, list(range(8)), 1)
                for expected_token in (32, 33):
                    batch, prefill = scheduler.schedule()
                    self.assertTrue(prefill)
                    self.assertEqual(batch, [decoding, arriving])
                    self.assertFalse(decoding.is_prefill)
                    self.assertEqual([s.num_scheduled_tokens for s in batch], [1, 3])
                    scheduler.postprocess(batch, [expected_token, 999], prefill)
                    self.assertEqual(arriving.completion_token_ids, [])
                self.assertEqual(decoding.completion_token_ids, [31, 32, 33])
                batch, prefill = scheduler.schedule()
                self.assertEqual(arriving.num_scheduled_tokens, 2)
                scheduler.postprocess(batch, [44], prefill)
                self.assertEqual(arriving.completion_token_ids, [44])
                self.assertTrue(scheduler.is_finished())
                self.assertEqual(len(scheduler.block_manager.free_block_ids), 4)

    def test_prefix_shared_only_after_page_completed(self):
        scheduler = self.make_scheduler(128)
        prefix = [9] * 256
        source = self.add(scheduler, prefix + [1], 1)
        follower = self.add(scheduler, prefix + [2], 1)
        for expected_cached_pages in (0, 1):
            batch, prefill = scheduler.schedule()
            self.assertEqual(batch, [source])
            scheduler.postprocess(batch, [99], prefill)
            self.assertEqual(scheduler.block_manager.can_allocate(follower), expected_cached_pages)
        batch, prefill = scheduler.schedule()
        self.assertEqual(batch, [source, follower])
        self.assertEqual(source.block_table[0], follower.block_table[0])
        self.assertEqual([s.num_scheduled_tokens for s in batch], [1, 1])
        scheduler.postprocess(batch, [3, 4], prefill)
        self.assertEqual(source.completion_token_ids, [3])
        self.assertEqual(follower.completion_token_ids, [4])
        self.assertEqual(len(scheduler.block_manager.used_block_ids), 0)

    def test_preempted_decode_can_resume_past_a_partly_cached_prompt(self):
        scheduler = self.make_scheduler(16, pages=2)
        # The long prompt pins the last free page just before the decoding
        # request crosses a KV page boundary. Both sequences must drain.
        first = self.add(scheduler, [3] * 254, 4)
        while not first.num_completion_tokens:
            batch, prefill = scheduler.schedule()
            scheduler.postprocess(batch, [7], prefill)
        second = self.add(scheduler, [5] * 90, 2)
        for _ in range(100):
            if scheduler.is_finished():
                break
            batch, prefill = scheduler.schedule()
            self.assertLessEqual(sum(s.num_scheduled_tokens for s in batch), 16)
            scheduler.postprocess(batch, [7] * len(batch), prefill)
        self.assertTrue(scheduler.is_finished())
        self.assertGreater(scheduler.preemptions, 0)
        self.assertEqual(first.completion_token_ids, [7] * 4)
        self.assertEqual(second.completion_token_ids, [7] * 2)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)

    def test_mixed_ipc_positions_page_tables_and_slots(self):
        import torch
        from nanovllm.utils.context import get_context, reset_context
        from engine.chunked_prefill import DecodeQuery
        from engine.nano_worker import ReplicaRunner
        scheduler = self.make_scheduler(4)
        seq = self.add(scheduler, [17, 19], 4)
        batch, prefill = scheduler.schedule()
        scheduler.postprocess(batch, [23], prefill)
        self.add(scheduler, [30, 31, 32, 33], 1)
        batch, prefill = scheduler.schedule()
        decoded, prompt = pickle.loads(pickle.dumps(batch))
        self.assertTrue(prefill)
        self.assertEqual(decoded.token_ids, [])
        self.assertEqual(seq.num_cached_tokens, 2)
        runner = object.__new__(ReplicaRunner)
        runner.block_size = 256
        # Only the host-to-CUDA copies are bypassed. Inspect exactly the
        # metadata the pinned worker passes to FlashAttention.
        tensor = torch.tensor
        def cpu_tensor(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return tensor(*args, **kwargs)
        try:
            with patch.object(torch, "tensor", cpu_tensor), patch.object(torch.Tensor, "cuda", lambda t, **kw: t):
                ids, positions = runner.prepare_prefill([DecodeQuery(decoded), prompt])
            self.assertEqual(ids.tolist(), [23, 30, 31, 32])
            self.assertEqual(positions.tolist(), [2, 0, 1, 2])
            ctx = get_context()
            self.assertEqual(ctx.cu_seqlens_q.tolist(), [0, 1, 4])
            self.assertEqual(ctx.cu_seqlens_k.tolist(), [0, 3, 6])
            self.assertEqual(ctx.block_tables.tolist(), [[0], [1]])
            self.assertEqual(ctx.slot_mapping.tolist(), [2, 256, 257, 258])
        finally:
            reset_context()
