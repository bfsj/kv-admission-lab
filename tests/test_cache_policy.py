"""Exercise cache-off across page publication, continuation and subsequent requests."""

import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("nanovllm"), "requires pinned nano-vLLM")
class CacheSwitchTests(unittest.TestCase):
    def test_first_page_is_shared_only_when_enabled(self):
        from engine.cache_policy import ServingScheduler
        from nanovllm.engine.sequence import Sequence
        from nanovllm.sampling_params import SamplingParams
        cfg = SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=512,
                              eos=-1, num_kvcache_blocks=4, kvcache_block_size=256)
        for guarded in (False,True):
            for mixed in (False,True):
                for share in (False,True):
                    with self.subTest(guarded=guarded,mixed=mixed,share=share):
                        scheduler = ServingScheduler(cfg, guarded, 128 if mixed else None, prefix_cache=share)
                        for suffix in (2,3):
                            seq = Sequence([100]*256 + [suffix], SamplingParams(max_tokens=2))
                            seq.arrival = 0
                            scheduler.add(seq)
                            first = True
                            while not scheduler.is_finished():
                                batch,prefill = scheduler.schedule()
                                if first:
                                    self.assertEqual(seq.num_cached_tokens, 256 if share and suffix==3 else 0)
                                    first=False
                                scheduler.postprocess(batch,[1],prefill)
                            self.assertEqual(seq.completion_token_ids,[1,1])
                        self.assertEqual(len(scheduler.block_manager.free_block_ids),4)
