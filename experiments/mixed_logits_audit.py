"""Compare paged mixed logits to full-context logits at identical token histories."""

import argparse
import json
from pathlib import Path
import pickle
import random
from time import monotonic, time

import torch
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from engine.chunked_prefill import DecodeQuery
from engine.nano_worker import ReplicaRunner
from checks.replica_audit import prefill
from experiments.replica_bench import MeasuredScheduler


def compare(runner, config, guarded, mixed):
    sched = MeasuredScheduler(config, guarded, chunk_budget=128 if mixed else None)
    rng = random.Random(2923)
    prefix = [rng.randrange(1000, 32000) for _ in range(256)]
    suffix = [rng.randrange(1000, 32000) for _ in range(430)]
    prompts = [prefix + [23], [102, 303, 44, 55], [31, 109, 45, 39],
               prefix + suffix[:390], suffix[:310]]
    seqs = [Sequence(seq, SamplingParams(max_tokens=n, ignore_eos=True))
            for seq, n in zip(prompts, [1, 16, 16, 4, 4])]
    def add(i):
        seq = seqs[i]
        seq.rid, seq.arrival = i, monotonic()
        sched.add(seq)
    add(0)  # Populate a complete prefix page, then let the first request finish.
    steps, comparisons = [], []
    injected = False
    while True:
        if sched.is_finished():
            if not hasattr(seqs[1], "rid"):
                add(1)
                add(2)
            else:
                break
        if not injected and min(s.num_completion_tokens for s in seqs[1:3]) == 4:
            add(3)
            add(4)
            injected = True
        batch, is_prefill = sched.schedule()
        roles = [s.is_prefill for s in batch]
        chunks = [s.num_scheduled_tokens for s in batch]
        starts = [s.num_cached_tokens for s in batch]
        steps.append(dict(step=len(steps), rids=[s.rid for s in batch], prefill=roles,
                          cached=starts, scheduled=chunks))
        # Exercise nano-vLLM's actual sequence wire representation. Decode rows carry last_token only.
        transported = pickle.loads(pickle.dumps(batch))
        for s in transported:
            s.temperature = 1.0
        if is_prefill and not transported[0].token_ids:
            transported = [s if s.token_ids else DecodeQuery(s) for s in transported]
        captured = []
        def capture(scores, temperatures):
            captured.append(scores.float())
            return scores.argmax(dim=-1)
        runner.sampler = capture
        generated = runner.run(transported, is_prefill)
        # Reference uses dedicated scratch pages outside the scheduler's page pool.
        for j, s in enumerate(batch):
            end = starts[j] + chunks[j]
            if end < len(s):
                continue
            gold = prefill(runner, s.token_ids[:end], [16, 17, 18, 19])
            scores = captured[0][j]
            if not torch.isfinite(scores).all() or not torch.isfinite(gold).all():
                raise ValueError("nonfinite score")
            top = gold.topk(5)
            expected, predicted = int(gold.argmax()), generated[j]
            comparisons.append(dict(step=len(steps)-1, id=s.rid, output_step=s.num_completion_tokens+1,
                        mixed_batch=any(roles) and not all(roles), role="prefill" if roles[j] else "decode",
                        expected=expected, predicted=predicted, reference_top5_ids=top.indices.tolist(),
                        reference_top5_scores=top.values.tolist(), reference_score_of_prediction=float(gold[predicted]),
                        cosine=float(torch.nn.functional.cosine_similarity(gold, scores, dim=0))))
            generated[j] = expected  # Keep every subsequent history identical to the reference.
        sched.postprocess(batch, generated, is_prefill)
    first_long = next(s for s in steps if 3 in s["rids"])
    assert first_long["cached"][first_long["rids"].index(3)] == 256
    assert len(comparisons) == 41 and all(s.is_finished for s in seqs)
    assert sched.preemptions == 0 and (not mixed or any(c["mixed_batch"] for c in comparisons))
    return dict(guarded=guarded, mixed=mixed, steps=steps, comparisons=comparisons)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg = Config(args.model, max_num_batched_tokens=128, max_num_seqs=16, max_model_len=1024,
                 num_kvcache_blocks=16)
    runner = ReplicaRunner(cfg, 0, 20)
    try:
        with args.out.open("x", encoding="utf8") as log:
            for guarded in (False, True):
                for mixed in (False, True):
                    start = time()
                    result = compare(runner, cfg, guarded, mixed)
                    print(json.dumps(dict(start=start, end=time(), **result)), file=log, flush=True)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
