"""Compare colocated replicas with a real CPU-staged KV handoff on two GPUs."""

import argparse
from collections import deque
from contextlib import contextmanager
import hashlib
import importlib.metadata as metadata
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time


def workload(profile, count, seed):
    rng = random.Random(seed)
    lengths, outputs = {
        "input_heavy": ([511, 512, 513], 5), "output_heavy": ([47, 48, 49], 28),
        "boundary": ([255, 256, 257], 5)
    }[profile]
    return [dict(id=i, prompt=[rng.randrange(1000, 32000) for _ in range(lengths[i % 3])],
                 outputs=outputs) for i in range(count)]


def receive(conn):
    kind, body = conn.recv()
    if kind == "error":
        raise RuntimeError(body)
    return kind, body


@contextmanager
def workers(model, temp):
    from pd_worker import worker
    paths = [temp/f"kv-slot-{i}" for i in range(2)]
    for p in paths:
        p.touch()
    context = mp.get_context("spawn")
    conns, processes = [], []
    try:
        for i in range(2):
            control, remote = context.Pipe()
            process = context.Process(target=worker, args=(remote, i, model, paths))
            process.start()
            remote.close()
            conns.append(control)
            processes.append(process)
        cards = []
        for conn in conns:
            event, card = receive(conn)
            if event != "ready":
                raise RuntimeError(event)
            cards.append(card)
        yield conns, cards
    finally:
        for conn in conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for process in processes:
            process.join(timeout=15)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for conn in conns:
            conn.close()


def run_case(conns, jobs, mode, audit=False):
    pending = deque(jobs)
    # Two payloads can be outstanding; a slot is reclaimed only after D finishes.
    available = deque([0, 1])
    staged = deque()
    busy = [False, False]
    tasks, tokens = [], {j["id"]: [] for j in jobs}
    completed = 0
    wall = time.time()
    start = time.monotonic_ns()
    def dispatch(device, role, job, **extra):
        conns[device].send(dict(role=role, job=job, audit=audit, **extra))
        busy[device] = True
    while completed < len(jobs):
        if mode == "replicas":
            for card in range(2):
                if pending and not busy[card]:
                    dispatch(card, "full", pending.popleft())
        else:
            if pending and available and not busy[0]:
                dispatch(0, "prefill", pending.popleft(), slot=available.popleft())
            if staged and not busy[1]:
                old = staged.popleft()
                dispatch(1, "decode", jobs[old["id"]], slot=old["slot"], first=old["first"])
        ready = wait(conns, timeout=60)
        if not ready:
            raise TimeoutError("no GPU worker progress in 60s")
        for conn in ready:
            card = conns.index(conn)
            kind, data = receive(conn)
            if kind == "token":
                data.update(worker=card, received_ns=time.monotonic_ns())
                tokens[data["id"]].append(data)
            elif kind == "finished":
                data.update(worker=card)
                tasks.append(data)
                busy[card] = False
                if data["role"] == "prefill":
                    staged.append(data)
                else:
                    completed += 1
                    if data["role"] == "decode":
                        available.append(data["slot"])
            else:
                raise ValueError(kind)
    return dict(mode=mode, audit=audit, start_ns=start, end_ns=time.monotonic_ns(), wall_start=wall,
                wall_end=time.time(), steps=tasks, rows=[dict(id=j["id"], prompt_tokens=len(j["prompt"]),
                events=tokens[j["id"]]) for j in jobs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("PD_MODEL"), required="PD_MODEL" not in os.environ)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.count < 3 or args.pairs < 2:
        parser.error("use at least 3 requests and 2 pairs")
    args.out.mkdir(exist_ok=False, parents=True)
    traces = {name:workload(name, args.count, seed)
              for name, seed in [("input_heavy", 117), ("output_heavy", 171)]}
    (args.out/"trace.json").write_text(json.dumps(traces))
    files = ["pd_worker.py", "pd_study.py", "nano_worker.py", "replica_audit.py"]
    import inspect
    import nano_worker
    import replica_audit
    import nanovllm
    root = Path(__file__).resolve().parent
    sources = [root/files[0], root/files[1], Path(inspect.getfile(nano_worker)),
               Path(inspect.getfile(replica_audit))]
    env = dict(model=args.model, packages={k:metadata.version(k) for k in ("torch","flash-attn","transformers")},
               mask=os.environ["CUDA_VISIBLE_DEVICES"], pages=8, block_size=256, batch=1,
               count=args.count, pairs=args.pairs, normal_pages=4, audit_pages=4,
               model_config_sha256=hashlib.sha256((Path(args.model)/"config.json").read_bytes()).hexdigest(),
               source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
               upstream=subprocess.check_output(["git", "-C", str(Path(nanovllm.__file__).resolve().parents[1]),
                                                 "rev-parse", "HEAD"],text=True).strip())
    with tempfile.TemporaryDirectory(prefix="pd-slots-", dir="/dev/shm") as d, workers(args.model, Path(d)) as (conns, cards):
        env["cards"] = cards
        (args.out/"environment.json").write_text(json.dumps(env, indent=2))
        with (args.out/"cases.jsonl").open("x", buffering=1) as f:
            def run(jobs, mode, phase, name, trial):
                row = run_case(conns, jobs, mode, audit=(phase == "audit"))
                row.update(phase=phase, profile=name, trial=trial)
                print(json.dumps(row), file=f)
                print(phase, name, trial, mode, round(row["wall_end"]-row["wall_start"], 3), flush=True)
            for mode in ("replicas", "pd"):
                run(workload("boundary", 3, 911), mode, "audit", "boundary", 0)
                for name in traces:
                    run(traces[name][:3], mode, "warmup", name, 0)
            for trial in range(1, args.pairs+1):
                names = list(traces) if trial % 2 else list(reversed(traces))
                for name in names:
                    modes = ["replicas","pd"] if (trial + (name=="input_heavy"))%2 else ["pd","replicas"]
                    for mode in modes:
                        run(traces[name], mode, "measure", name, trial)


if __name__ == "__main__":
    main()
