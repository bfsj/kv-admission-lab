"""Qwen factorial benchmark with real page tables, one worker, and paired traces."""

import argparse
from dataclasses import asdict
from importlib import metadata
from itertools import product
import json
import os
from pathlib import Path
import time

import torch
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context
from transformers import AutoTokenizer

from engine.cache_policy import ServingScheduler
from experiments.mixed_study import reference
from engine.nano_worker import ReplicaRunner
from experiments.nine_streams import prompts
from experiments.routing_study import text_trace
from engine.workload import Request, fingerprint


ARMS = list(product((128, 512), (False, True), (False, True)))


class PageProbeRunner(ReplicaRunner):
    """Retain small CUDA metadata tensors at first admission for post-run audit."""

    capture = False
    last_prefill = None

    def prepare_prefill(self, seqs):
        ids, positions = super().prepare_prefill(seqs)
        if self.capture:
            ctx = get_context()
            self.last_prefill = (ctx.cu_seqlens_q, ctx.cu_seqlens_k, ctx.block_tables)
        return ids, positions


class TrackingScheduler(ServingScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.preempted_ids = set()

    def preempt(self, seq):
        self.preempted_ids.add(seq.rid)
        super().preempt(seq)


def request_seq(r):
    seq = Sequence(list(r.prompt), SamplingParams(max_tokens=r.output_tokens, ignore_eos=True))
    seq.rid = r.id
    seq.arrival = time.monotonic()
    return seq


def drive(runner, scheduler, trace, *, inject=False, prime=None):
    # Static inputs and per-request storage are prepared before the service clock.
    seqs = [request_seq(r) for r in trace]
    rows = [dict(id=r.id, cohort=r.cohort, arrival_ms=r.arrival_ms, token_ms=[],
                 first_page_ids=None) for r in trace]
    launches = []
    if prime is not None:
        drive(runner, scheduler, [prime])
    start_wall = time.time()
    start = time.monotonic()
    marker = None
    cursor = steps = 0
    while cursor < len(trace) or not scheduler.is_finished():
        now = (time.monotonic() - start) * 1000
        if inject and marker is None and all(len(r["token_ms"]) >= 8 for r in rows[:9]):
            if any(len(r["token_ms"]) != 8 for r in rows[:9]):
                raise RuntimeError("the incumbents did not reach a common insertion boundary")
            marker = now
        while cursor < len(trace):
            if inject and cursor == 9:
                if marker is None:
                    break
                rows[cursor]["arrival_ms"] = marker
            if rows[cursor]["arrival_ms"] > now:
                break
            seqs[cursor].arrival = start + rows[cursor]["arrival_ms"] / 1000
            scheduler.add(seqs[cursor])
            cursor += 1
        if scheduler.is_finished():
            if cursor < len(trace):
                time.sleep(min(0.001, max(0, (rows[cursor]["arrival_ms"] - now) / 1000)))
            continue
        batch, is_prefill = scheduler.schedule()
        tagged = []
        for i, seq in enumerate(batch):
            row = rows[seq.rid]
            if row["first_page_ids"] is None:
                if seq.num_cached_tokens % runner.block_size:
                    raise AssertionError("first-admission reuse must be page aligned")
                row["first_page_ids"] = seq.block_table[:seq.num_cached_tokens // runner.block_size]
                tagged.append((i, seq))
        before = [seq.num_completion_tokens for seq in batch]
        runner.capture = bool(tagged)
        tokens = runner.run(batch, is_prefill)
        scheduler.postprocess(batch, tokens, is_prefill)
        emitted_ms = (time.monotonic() - start) * 1000
        for seq, n in zip(batch, before, strict=True):
            if seq.num_completion_tokens > n:
                rows[seq.rid]["token_ms"].append(emitted_ms)
        if tagged:
            if not is_prefill or runner.last_prefill is None:
                raise AssertionError("first submission missing GPU launch metadata")
            launches.append((steps, [(i,s.rid) for i,s in tagged], runner.last_prefill))
            runner.last_prefill = None
        steps += 1
    end_wall = time.time()
    probe_rows = []
    for step, tagged_ids, (q_gpu, k_gpu, table_gpu) in launches:
        q, k = q_gpu.tolist(), k_gpu.tolist()
        table = table_gpu.tolist() if table_gpu is not None else None
        for index, rid in tagged_ids:
            cached = (k[index+1]-k[index]) - (q[index+1]-q[index])
            pages = table[index][:cached // runner.block_size] if cached else []
            if pages != rows[rid]["first_page_ids"] or cached != len(pages)*runner.block_size:
                raise AssertionError("CUDA attention launch and first-admission record disagree")
            probe_rows.append(dict(id=rid, cached_tokens=cached, physical_pages=pages, step=step))
    for row, seq in zip(rows, seqs, strict=True):
        row["tokens"] = seq.completion_token_ids
        if len(row["tokens"]) != seq.max_tokens or len(row["token_ms"]) != seq.max_tokens:
            raise RuntimeError("incomplete request")
    return dict(start=start_wall, end=end_wall, steps=steps, preemptions=scheduler.preemptions,
                preempted_ids=sorted(scheduler.preempted_ids),
                rows=rows, worker_page_checks=probe_rows, marker_ms=marker)


def record(out, obj):
    print(json.dumps(obj, separators=(",", ":"), allow_nan=False), file=out, flush=True)


def boundary_trace(seed, incoming):
    old, long_prompt = prompts(seed)
    trace = [Request(i, 0, "incumbent", tuple(p), 24) for i, p in enumerate(old)]
    if incoming:
        trace.append(Request(9, 0, "incoming", tuple(long_prompt), 8))
    prime = Request(0, 0, "prime", tuple(long_prompt[:512]+[42]), 1)
    return trace, prime


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--trials", type=int, default=4)
    args = parser.parse_args()
    if args.count < 8 or not 1 <= args.trials <= 8:
        parser.error("count >= 8 and 1 <= trials <= 8 required")
    args.out.mkdir(exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    trace = text_trace(tok, 36, args.count, 17)
    warm = text_trace(tok, 36, 8, 81)
    cfg = {n: Config(args.model, max_num_batched_tokens=n, max_model_len=1024, max_num_seqs=16,
                     num_kvcache_blocks=16) for n in (128, 512)}
    spec = dict(trace_sha256=fingerprint(trace), model=args.model, seed=17, rate=36, page_tokens=256,
                pages=16, max_seqs=16, arms=ARMS, trials=args.trials, packages={p:metadata.version(p)
                for p in ("torch", "flash-attn", "transformers")}, mask=os.environ.get("CUDA_VISIBLE_DEVICES"))
    (args.out/"environment.json").write_text(json.dumps(spec, indent=2))
    with (args.out/"trace.jsonl").open("x") as out:
        for r in trace:
            record(out, asdict(r))
    runner = PageProbeRunner(cfg[512], 0, 16)
    def scheduler(arm):
        budget, mixed, share = arm
        return TrackingScheduler(cfg[budget], False, budget if mixed else None, prefix_cache=share)
    try:
        with (args.out/"warmup.jsonl").open("x") as out:
            for arm in ARMS:
                record(out, dict(arm=arm, **drive(runner, scheduler(arm), warm)))
        with (args.out/"cases.jsonl").open("x") as out:
            for t in range(args.trials):
                # Pair each order with its reverse, rotate the arm going first.
                order = ARMS[2*(t//2):] + ARMS[:2*(t//2)]
                for arm in order[::1 if t%2 == 0 else -1]:
                    record(out, dict(trial=t+1, arm=arm, **drive(runner, scheduler(arm), trace)))
                    print("tickets", t+1, arm, flush=True)
        with (args.out/"boundaries.jsonl").open("x") as out:
            # Independent diagnostic at an exact output-token boundary.
            for t in range(args.trials):
                for arm in ARMS[::1 if t%2 == 0 else -1]:
                    for incoming in ((False, True) if t%2 == 0 else (True, False)):
                        workload, prime = boundary_trace(291+t, incoming)
                        result = drive(runner, scheduler(arm), workload, inject=True, prime=prime)
                        record(out, dict(trial=t+1, arm=arm, incoming=incoming, **result))
                print("boundary", t+1, flush=True)
    finally:
        torch.distributed.destroy_process_group()
    del runner
    torch.cuda.empty_cache()
    with (args.out/"reference.jsonl").open("x") as out:
        for row in reference(args.model, trace):
            record(out,row)


if __name__ == "__main__":
    main()
