"""Inject one cold request at a token boundary shared by nine active streams."""

import argparse
import hashlib
import json
import random
from itertools import permutations
from pathlib import Path
from statistics import median
from time import monotonic, time


OLD_COUNT = 9
MARKER = 8
OLD_LENGTH = 12
OLD_OUTPUT = 24
NEW_OUTPUT = 8
INPUT = {"none": 0, "short": 64, "long": 768}
POLICIES = {"stock4096": 4096, "stock128": 128, "mixed128": 128}
ORDERS = list(permutations(INPUT))


def prompts(seed):
    rng = random.Random(seed)
    old = [[100 + i] + rng.choices(range(400, 8000), k=OLD_LENGTH-1) for i in range(OLD_COUNT)]
    incoming = [300] + rng.choices(range(400, 8000), k=INPUT["long"]-1)
    return old, incoming


def signature(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def observations(times, inserted_at):
    if len(times) != OLD_OUTPUT or not times[MARKER-1] <= inserted_at < times[MARKER]:
        raise ValueError("late injection or incomplete incumbent")
    gaps = [b-a for a, b in zip(times, times[1:])]
    post = gaps[MARKER-1:]
    return dict(crossing_ms=post[0], worst_after_marker_ms=max(post),
                gaps_over_100_after_marker=sum(g > 100 for g in post),
                remaining_latency_ms=times[-1] - inserted_at)


def run_case(config, conn, seed, policy, scenario):
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams
    from experiments.replica_bench import MeasuredScheduler, receive

    if policy == "mixed128":
        scheduler = MeasuredScheduler(config, False, chunk_budget=128)
    else:
        scheduler = MeasuredScheduler(config, False)
    old, incoming = prompts(seed)
    inputs = old + ([incoming[:INPUT[scenario]]] if INPUT[scenario] else [])
    # Materialize inputs and potential new sequence before starting the clock.
    streams = [Sequence(ids, SamplingParams(max_tokens=OLD_OUTPUT if i < OLD_COUNT else NEW_OUTPUT,
                                             ignore_eos=True)) for i, ids in enumerate(inputs)]
    for i, seq in enumerate(streams):
        seq.rid = i
    for seq in streams[:OLD_COUNT]:
        scheduler.add(seq)
    events = [[] for seq in streams]
    rows = []
    injected = None
    initial_step = None
    new_first_selected = None
    new_first_cached = None
    started_unix = time()
    start = monotonic()
    def elapsed():
        return (monotonic()-start)*1000

    while not scheduler.is_finished():
        if injected is None and all(len(x) >= MARKER for x in events[:OLD_COUNT]):
            if any(len(x) != MARKER for x in events[:OLD_COUNT]):
                raise RuntimeError("incumbents did not reach the same token boundary")
            injected = elapsed()
            initial_step = len(rows)
            if scenario != "none":
                scheduler.add(streams[-1])
        select_at = elapsed()
        batch, prefill = scheduler.schedule()
        ready_at = elapsed()
        if not batch or len(rows) >= 200:
            raise RuntimeError("scheduler did not progress within the step bound")
        if new_first_selected is None and scenario != "none" and streams[-1] in batch:
            new_first_selected = ready_at
            new_first_cached = streams[-1].num_cached_tokens
        before = [seq.num_completion_tokens for seq in batch]
        roles = [bool(seq.is_prefill) for seq in batch]
        chunks = [seq.num_scheduled_tokens for seq in batch]
        cached = [seq.num_cached_tokens for seq in batch]
        partial = [role and n + c < len(seq) for seq, role, n, c in zip(batch, roles, chunks, cached)]
        send_at = elapsed()
        conn.send((batch, prefill))
        ids = receive(conn, "tokens")
        return_at = elapsed()
        if len(ids) != len(batch):
            raise RuntimeError("worker returned an incomplete batch")
        scheduler.postprocess(batch, ids, prefill)
        token_at = elapsed()
        emitted = []
        for seq, n in zip(batch, before):
            if seq.num_completion_tokens > n:
                events[seq.rid].append(token_at)
                emitted.append(seq.rid)
        rows.append(dict(step=len(rows), select_ms=select_at, selected_ms=ready_at, send_ms=send_at,
                         returned_ms=return_at, delivered_ms=token_at, prefill_kernel=prefill,
                         ids=[s.rid for s in batch], prefill_rows=roles, scheduled_tokens=chunks,
                         cached_before=cached, partial=partial, emitted=emitted))
    if injected is None or (scenario != "none" and new_first_cached != 0):
        raise RuntimeError("missing marker or incoming request reused cached context")
    if any(len(ts) != seq.max_tokens for seq, ts in zip(streams, events)):
        raise RuntimeError("incomplete output budget")
    if any(sum(row["scheduled_tokens"]) > POLICIES[policy] for row in rows):
        raise RuntimeError("per-step token budget violated")
    measurements = [observations(ts, injected) for ts in events[:OLD_COUNT]]
    return dict(policy=policy, scenario=scenario, seed=seed, start_unix=started_unix, end_unix=time(),
                marker_ms=injected, marker_next_step=initial_step, steps=rows,
                preemptions=scheduler.preemptions, first_cached_new=new_first_cached,
                streams=[dict(id=i, input_tokens=len(inputs[i]), input_sha256=signature(inputs[i]),
                              token_ms=ts, token_ids=seq.completion_token_ids,
                              **(measurements[i] if i < OLD_COUNT else {}))
                         for i, (seq, ts) in enumerate(zip(streams, events))],
                summary=dict(crossing_ms=median(x["crossing_ms"] for x in measurements),
                             worst_after_marker_ms=max(x["worst_after_marker_ms"] for x in measurements),
                             remaining_latency_ms=median(x["remaining_latency_ms"] for x in measurements),
                             incumbent_gap_violations=sum(x["gaps_over_100_after_marker"] for x in measurements),
                             new_wait_ms=None if new_first_selected is None else new_first_selected-injected,
                             new_ttft_ms=None if scenario == "none" else events[-1][0] - injected,
                             new_done_ms=None if scenario == "none" else events[-1][-1] - injected,
                             mixed_steps=sum(any(r["prefill_rows"]) and not all(r["prefill_rows"]) for r in rows),
                             partial_steps=sum(any(r["partial"]) for r in rows)))


def main():
    from nanovllm.config import Config
    from experiments.replica_bench import replicas
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True, help="fresh output directory")
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=["stock4096", "stock128", "mixed128"])
    p.add_argument("--device", type=int, default=0, help="logical CUDA device after CUDA_VISIBLE_DEVICES")
    args = p.parse_args()
    if len(args.policies) != len(set(args.policies)):
        p.error("duplicate policies")
    args.output.mkdir(exist_ok=False)
    configs = {policy: Config(args.model, max_num_batched_tokens=POLICIES[policy], max_model_len=1024,
                              max_num_seqs=16, num_kvcache_blocks=16) for policy in args.policies}
    config_path = args.output / "config.json"
    spec = dict(model=args.model, pages=16, page_size=256, max_model_len=1024, max_num_seqs=16,
                old_inputs=OLD_LENGTH, old_output=OLD_OUTPUT, old_streams=OLD_COUNT, inserted_after=MARKER,
                new_inputs=INPUT, new_output=NEW_OUTPUT, policies={k:POLICIES[k] for k in args.policies},
                trials=6, start_unix=time(), warmup_seed=1, trial_seeds=list(range(291,297)))
    config_path.write_text(json.dumps(spec, indent=2)+"\n")
    with replicas([args.device], args.model, 16) as (conns, workers):
        spec["workers"] = workers
        config_path.write_text(json.dumps(spec, indent=2)+"\n")
        with (args.output / "cases.jsonl").open("x", buffering=1) as f:
            def run(policy, scenario, seed, trial):
                record = run_case(configs[policy], conns[0], seed, policy, scenario)
                record.update(trial=trial, warmup=trial == 0)
                print(json.dumps(record, separators=(",", ":")), file=f)
                print(trial, policy, scenario, round(record["summary"]["crossing_ms"], 2), flush=True)
            for policy in args.policies:
                for scenario in INPUT:
                    run(policy, scenario, 1, 0)
            for trial, order in enumerate(ORDERS, 1):
                policies = args.policies if trial % 2 else args.policies[::-1]
                for policy in policies:
                    for scenario in order:
                        run(policy, scenario, 290+trial, trial)


if __name__ == "__main__":
    main()
