"""Single-GPU 2 x 2 comparison with replayable arrivals and a full-context reference."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import time

import torch
from nanovllm.config import Config
from transformers import AutoTokenizer

from engine.nano_worker import ReplicaRunner
from checks.replica_audit import prefill
from experiments.replica_bench import replay, replicas
from experiments.routing_study import text_trace
from engine.workload import fingerprint


ARMS = [("stock", False), ("stock", True), ("guarded", False), ("guarded", True)]
# Balanced first-order carryover: each arm occupies each position once.
ORDERS = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]


def write_records(path, rows):
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row), file=f)


@torch.inference_mode()
def reference(model, trace):
    # No reuse across steps: rewrite the full prompt + reference output prefix on each call.
    cfg = Config(model, max_num_batched_tokens=1024, max_model_len=1024, max_num_seqs=1)
    runner = ReplicaRunner(cfg, 0, 6)
    try:
        for request in trace:
            history, steps = list(request.prompt), []
            for _ in range(request.output_tokens):
                logits = prefill(runner, history, list(range(6)))
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite full-context scores")
                top = logits.topk(5)
                token = int(logits.argmax())
                steps.append(dict(token=token, ids=top.indices.tolist(), logits=top.values.tolist()))
                history.append(token)
            yield dict(id=request.id, steps=steps)
    finally:
        torch.distributed.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--references", type=int, default=16)
    p.add_argument("--rate", type=int, default=36)
    p.add_argument("--pages", type=int, default=16)
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.references <= args.count or min(args.rate, args.pages, args.budget) < 1:
        p.error("use positive dimensions and at most count reference requests")
    args.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    trace = text_trace(tok, args.rate, args.count, args.seed)
    cfg = Config(args.model, max_num_batched_tokens=args.budget, max_model_len=1024,
                 max_num_seqs=16, num_kvcache_blocks=args.pages)
    write_records(args.out/"trace.jsonl", (asdict(r) for r in trace))
    files = ["experiments/mixed_study.py", "experiments/replica_bench.py", "engine/nano_worker.py",
             "engine/chunked_prefill.py", "checks/replica_audit.py", "experiments/routing_study.py",
             "experiments/gpu_watch.py"]
    root = Path(__file__).resolve().parents[1]
    env = dict(model=Path(args.model).name, model_path=args.model, trace_sha256=fingerprint(trace),
               seed=args.seed, target_rps=args.rate, pages=args.pages, budget=args.budget,
               trace_count=args.count, reference_count=args.references, host=platform.node(),
               wall_start=time.time(), gpu_mask=os.environ["CUDA_VISIBLE_DEVICES"],
               packages={k:metadata.version(k) for k in ["torch","transformers","flash-attn","triton"]},
               source_sha256={Path(f).name:sha256((root/f).read_bytes()).hexdigest() for f in files},
               model_config_sha256=sha256((Path(args.model)/"config.json").read_bytes()).hexdigest())
    with replicas([0], args.model, args.pages) as (conns, cards):
        env["cards"] = cards
        (args.out/"environment.json").write_text(json.dumps(env, indent=2))
        warm = text_trace(tok, args.rate, 16, args.seed+1)
        with (args.out/"warmup.jsonl").open("x") as f:
            for policy, mixed in ARMS:
                start = time.time()
                stats, _ = replay(warm, conns, cfg, policy, "rr", 250, 100,
                                  chunk_budget=args.budget if mixed else None)
                print(json.dumps(dict(start=start, end=time.time(), policy=policy, mixed=mixed,
                                      stats=stats)), file=f, flush=True)
        with (args.out/"cases.jsonl").open("x", encoding="utf8") as f:
            for trial, order in enumerate(ORDERS, 1):
                for arm in order:
                    policy, mixed = ARMS[arm]
                    rows = []
                    start = time.time()
                    stats, tokens = replay(trace, conns, cfg, policy, "rr", 250, 100, rows,
                                           chunk_budget=args.budget if mixed else None, record_times=True)
                    end = time.time()
                    for row, ids in zip(rows, tokens, strict=True):
                        row["output_ids"] = ids
                    print(json.dumps(dict(trial=trial, policy=policy, mixed=mixed, start=start,
                                          end=end, stats=stats, rows=rows)), file=f, flush=True)
                    print(trial, policy, mixed, stats["completed"], flush=True)
    write_records(args.out/"reference.jsonl", reference(args.model, trace[:args.references]))
    (args.out/"finished.json").write_text(json.dumps(dict(end=time.time())))


if __name__ == "__main__":
    main()
