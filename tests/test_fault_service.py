import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("nanovllm", "aiohttp", "tokenizers", "transformers")), "optional serving runtime")
class HTTPPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_public_generation_and_replay_with_both_scheduler_switches(self):
        from aiohttp.test_utils import TestClient, TestServer
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from engine.event_journal import EventJournal
        from engine.stream_api import Service, application

        raw = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "answer": 2}, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
        config = SimpleNamespace(max_num_seqs=4, num_kvcache_blocks=4, kvcache_block_size=256,
                                 max_num_batched_tokens=512, eos=-1, max_model_len=1024)
        for budget in (None, 128):
            for prefix_cache in (False, True):
                with self.subTest(budget=budget, prefix_cache=prefix_cache), TemporaryDirectory() as folder:
                    first_cached, max_selected = {}, []
                    async def infer(lane, batch, prefill):
                        for seq in batch:
                            first_cached.setdefault(seq.rid, seq.num_cached_tokens)
                        max_selected.append(sum(seq.num_scheduled_tokens for seq in batch))
                        return [2] * len(batch)

                    service = Service(config, 1, infer, chunk_budget=budget, prefix_cache=prefix_cache)
                    journal = EventJournal(Path(folder) / "test.sqlite")
                    try:
                        async with TestClient(TestServer(application(service, tok, journal))) as c:
                            for word in ("hello", "answer"):
                                resp = await c.post("/generate", json={"prompt":"hello " * 256 + word, "max_tokens":2})
                                self.assertEqual(resp.status, 200)
                                public_id = resp.headers["X-Request-ID"]
                                frames = (await resp.text()).strip().split("\n\n")
                                self.assertEqual([f.splitlines()[0] for f in frames], ["id: 1","id: 2","id: 3"])
                                replay = await c.get(f"/requests/{public_id}/events?after=1")
                                events = (await replay.json())["events"]
                                self.assertEqual([x["id"] for x in events], [2,3])
                                self.assertEqual([x["data"] for x in events],
                                                 [json.loads(f.splitlines()[-1][6:]) for f in frames[1:]])
                            self.assertEqual(list(first_cached.values()), [0, 256 if prefix_cache else 0])
                            self.assertLessEqual(max(max_selected), budget or 512)
                            self.assertEqual(service.metrics()["replicas"][0]["free"], 4)
                    finally:
                        journal.close()
