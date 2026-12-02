"""Replay the archived admissions; inspect all first divergences without timing the instrumented run."""

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import struct
import time

import torch
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import get_context, reset_context

from experiments.cache_factorial import TrackingScheduler, request_seq
from checks.check_output_consistency import ARMS, load_base, make_plan
from engine.nano_worker import ReplicaRunner
from checks.replica_audit import prefill
from engine.workload import Request


PAGE = 256
PAGES = 16
SCRATCH = [16, 17, 18, 19]


def prefix_digests(trace, output):
    result = {}
    for r in trace:
        h = sha256()
        prefix = []
        for token in r["prompt"] + output[r["id"]]:
            h.update(struct.pack("<I", token))
            prefix.append(h.digest())
        result[r["id"]] = prefix
    return result


def ranks(scores, candidates):
    scores = scores.float()
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite logits")
    values, ids = scores.topk(5)
    best = float(values[0])
    a = torch.tensor(best, dtype=torch.bfloat16)
    ulp = float(torch.nextafter(a, torch.tensor(float("inf"), dtype=a.dtype))) - best
    if ulp <= 0:
        raise RuntimeError("unexpected BF16 score unit")
    return dict(
        token=int(scores.argmax()),
        top_ids=ids.tolist(),
        top_scores=values.tolist(),
        top12_gap=best - float(values[1]),
        ulp=ulp,
        candidates={
            str(i): dict(
                score=float(scores[i]),
                rank=1 + int((scores > scores[i]).sum()),
                tied=int((scores == scores[i]).sum()),
            )
            for i in candidates
        },
    )


def page_hash(runner, p):
    return sha256(
        runner.kv_cache[:, :, p].contiguous().view(torch.uint8).cpu().numpy()
    ).hexdigest()


def forward(runner, batch, mode):
    ids, pos = runner.prepare_prefill(batch) if mode else runner.prepare_decode(batch)
    return runner.run_model(ids, pos, mode)


def cross_dispatch(runner, seq, candidates, relocate):
    """Cross the B=1 attention path with resident or recomputed-past K/V."""
    history = list(seq.token_ids)
    assert (
        seq.num_scheduled_tokens == 1
        and seq.num_cached_tokens == len(history) - 1
        and len(history) > 1
    )
    # Previous tokens occupy the scratch pages only. The target slot is overwritten by every dispatch.
    prefill(runner, history[:-1], SCRATCH)
    common = Sequence(history)
    common.block_table = SCRATCH[: common.num_blocks]
    common.num_cached_tokens = len(history) - 1
    common.num_scheduled_tokens = 1
    measures = {}
    variants = [("resident", seq), ("full_past", common)]
    if relocate:
        variants.append(("resident_copy", common))
    for provenance, query in variants:
        entries = {}
        for name, path in [("decode", False), ("varlen", True)]:
            scores = forward(runner, [query], path)[0].float()
            reset_context()
            entries[name] = ranks(scores, candidates)
        measures[provenance] = entries
        if provenance == "full_past" and relocate:
            # Reuse the SAME scratch table and sequence metadata to isolate the contents of past K/V.
            hashes = [sha256(), sha256()]
            count = changed = 0
            max_error = 0.0
            for j, (src, dst) in enumerate(
                zip(seq.block_table, common.block_table, strict=True)
            ):
                n = min(PAGE, max(0, common.num_cached_tokens - j * PAGE))
                actual = runner.kv_cache[:, :, src, :n]
                gold = runner.kv_cache[:, :, dst, :n]
                if n:
                    delta = (actual.float() - gold.float()).abs()
                    assert torch.isfinite(delta).all()
                    max_error = max(max_error, float(delta.max()))
                    count += delta.numel()
                    changed += int(torch.count_nonzero(delta))
                    for h, tensor in zip(hashes, (actual, gold), strict=True):
                        h.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
                    gold.copy_(actual)
            measures["previous_kv"] = dict(
                resident_sha256=hashes[0].hexdigest(),
                rebuilt_sha256=hashes[1].hexdigest(),
                count=count,
                changed=changed,
                max_abs=max_error,
                table=list(common.block_table),
            )
    return measures


def replay(
    runner, cfg, trace, case, answers, plan, arm, crossover=False, relocate=False
):
    out = answers[arm]
    sequences = [request_seq(Request(**r)) for r in trace]
    sched = TrackingScheduler(
        cfg, False, 128 if arm == "mixed" else None, prefix_cache=True
    )
    starts, emitted = defaultdict(list), defaultdict(list)
    for s in case["worker_page_checks"]:
        starts[s["step"]].append(s)
    for r in case["rows"]:
        for i, t in enumerate(r["token_ms"]):
            emitted[t].append((r["id"], i + 1))
    groups = iter(sorted(group) for _, group in sorted(emitted.items()))
    signatures = prefix_digests(trace, out)
    interesting = {(s["id"], s["position"], s["history_sha256"]): set() for s in plan}
    for s in plan:
        interesting[s["id"], s["position"], s["history_sha256"]].update(s["candidates"])
    cross_keys = {
        (s["id"], s["position"], s["history_sha256"])
        for s in plan
        if s["pair"] == ["original", "mixed"]
    }
    shared_hashes = {
        signatures[p["id"]][(j + 1) * PAGE - 1]
        for p in case["worker_page_checks"]
        for j in range(len(p["physical_pages"]))
    }
    resident, published = {}, {}
    observations, reuse, layout = [], [], []
    runner.kv_cache.fill_(float("nan"))
    checked_history = checked_writes = checked_outputs = 0
    for step in range(case["steps"]):
        for admit in starts[step]:
            sched.add(sequences[admit["id"]])
        batch, mode = sched.schedule()
        ids, pos = (
            runner.prepare_prefill(batch) if mode else runner.prepare_decode(batch)
        )
        ctx = get_context()
        actual_inputs, actual_pos, slots = (
            ids.tolist(),
            pos.tolist(),
            ctx.slot_mapping.tolist(),
        )
        tables = ctx.block_tables.tolist() if ctx.block_tables is not None else None
        if mode:
            q, k = ctx.cu_seqlens_q.tolist(), ctx.cu_seqlens_k.tolist()
            queries, lengths = (
                [b - a for a, b in zip(q, q[1:])],
                [b - a for a, b in zip(k, k[1:])],
            )
        else:
            queries, lengths = [1] * len(batch), ctx.context_lens.tolist()
        # Assess the real GPU launch, not the CPU scheduler's prefix prediction.
        offset = 0
        write_updates, complete, selected, emissions = [], [], [], []
        for i, seq in enumerate(batch):
            rid, n = seq.rid, seq.num_completion_tokens
            start, q = seq.num_cached_tokens, seq.num_scheduled_tokens
            end = start + q
            assert (
                q == queries[i]
                and end == lengths[i]
                and (tables is not None or start == 0)
            )
            table = tables[i] if tables is not None else seq.block_table
            for j in range(start):
                slot = table[j // PAGE] * PAGE + j % PAGE
                assert resident.get(slot) == signatures[rid][j], (
                    step,
                    rid,
                    j,
                    "KV history",
                )
            checked_history += start
            assert actual_inputs[offset : offset + q] == seq.token_ids[start:end]
            assert actual_pos[offset : offset + q] == list(range(start, end))
            for j, slot in enumerate(slots[offset : offset + q], start=start):
                assert slot == seq.block_table[j // PAGE] * PAGE + j % PAGE
                write_updates.append((slot, signatures[rid][j]))
                if (j + 1) % PAGE == 0 and signatures[rid][j] in shared_hashes:
                    complete.append((slot // PAGE, signatures[rid][j]))
            offset += q
            if end == len(seq):
                emissions.append((rid, n + 1))
                key = (rid, n + 1, signatures[rid][end - 1].hex())
                if key in interesting:
                    selected.append((i, seq, key, sorted(interesting[key])))
        assert offset == len(actual_inputs) == len(actual_pos) == len(slots)
        assert len({s for s, _ in write_updates}) == len(write_updates)
        for admission in starts[step]:
            i = next(j for j, s in enumerate(batch) if s.rid == admission["id"])
            cached = lengths[i] - queries[i]
            physical = tables[i][: cached // PAGE] if cached else []
            assert (
                cached == admission["cached_tokens"]
                and physical == admission["physical_pages"]
            )
            for j, p in enumerate(physical):
                sig = signatures[admission["id"]][PAGE * (j + 1) - 1]
                actual = page_hash(runner, p)
                assert published[p, sig] == actual
                reuse.append(
                    dict(
                        id=admission["id"],
                        step=step,
                        physical=p,
                        prefix_sha256=sig.hex(),
                        kv_sha256=actual,
                    )
                )
        scores = runner.run_model(ids, pos, mode)
        token_ids = scores.argmax(-1).tolist()
        reset_context()
        for i, seq in enumerate(batch):
            if (seq.rid, seq.num_completion_tokens + 1) in emissions:
                assert token_ids[i] == out[seq.rid][seq.num_completion_tokens], (
                    arm,
                    step,
                    seq.rid,
                    "free token replay",
                )
        if emissions:
            assert sorted(emissions) == next(groups)
        checked_outputs += len(emissions)
        checked_writes += len(write_updates)
        resident.update(write_updates)
        if selected:
            # Write targets are unique; keep joint-run results for all pages that a control can touch.
            pages = sorted({slot // PAGE for slot, _ in write_updates})
            backup = {p: runner.kv_cache[:, :, p].clone() for p in pages}
            same = forward(runner, batch, mode)
            reset_context()
            for i, seq, key, candidates in selected:
                joint = scores[i].float()
                solo = forward(runner, [seq], mode)[0].float()
                reset_context()
                # Restore the joint-run KV before inspecting the next target, even with a shared prefix.
                for p in pages:
                    runner.kv_cache[:, :, p].copy_(backup[p])
                gold = prefill(runner, seq.token_ids, SCRATCH)
                observations.append(
                    dict(
                        id=key[0],
                        position=key[1],
                        history_sha256=key[2],
                        step=step,
                        row=i,
                        shape=dict(
                            path="varlen" if mode else "decode",
                            rids=[s.rid for s in batch],
                            q=queries,
                            k=lengths,
                            role=[
                                "prefill" if s.is_prefill else "decode" for s in batch
                            ],
                        ),
                        pages=list(seq.block_table),
                        joint=ranks(joint, candidates),
                        solo=ranks(solo, candidates),
                        full=ranks(gold, candidates),
                        repeat_max_abs=float((same[i].float() - joint).abs().max()),
                        solo_max_abs=float((solo - joint).abs().max()),
                        full_max_abs=float((gold - joint).abs().max()),
                    )
                )
                if (
                    crossover
                    and key in cross_keys
                    and queries[i] == 1
                    and seq.num_cached_tokens > 0
                ):
                    observations[-1]["crossover"] = cross_dispatch(
                        runner, seq, candidates, relocate
                    )
                    for p in pages:
                        runner.kv_cache[:, :, p].copy_(backup[p])
            del same, backup
        for p, sig in complete:
            published[p, sig] = page_hash(runner, p)
        layout.append(
            dict(
                step=step, rids=[s.rid for s in batch], q=queries, k=lengths, mode=mode
            )
        )
        sched.postprocess(batch, token_ids, mode)
    assert sched.is_finished() and next(groups, None) is None
    assert all(s.completion_token_ids == out[s.rid] for s in sequences)
    assert sched.preemptions == case["preemptions"]
    return dict(
        arm=arm,
        steps=case["steps"],
        preemptions=sched.preemptions,
        checked_outputs=checked_outputs,
        checked_cached_positions=checked_history,
        checked_writes=checked_writes,
        reused_pages=reuse,
        layout=layout,
        observations=observations,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--crossover",
        action="store_true",
        help="also cross B=1 decode and varlen on native or rebuilt past KV",
    )
    parser.add_argument(
        "--relocate",
        action="store_true",
        help="also test both KV histories at identical physical page addresses",
    )
    args = parser.parse_args()
    if args.relocate and not args.crossover:
        parser.error("--relocate requires --crossover")
    trace, cases, answers = load_base(args.data)
    plan = make_plan(trace, answers)
    cfg = Config(
        args.model,
        max_num_batched_tokens=128,
        max_model_len=1024,
        max_num_seqs=16,
        num_kvcache_blocks=PAGES,
    )
    runner = ReplicaRunner(cfg, 0, PAGES + len(SCRATCH))
    try:
        with args.output.open("x", encoding="utf8") as f:
            for arm in ARMS[:2]:
                start = time.time()
                record = replay(
                    runner,
                    cfg,
                    trace,
                    cases[arm, 1],
                    answers,
                    plan,
                    arm,
                    args.crossover,
                    args.relocate,
                )
                record.update(
                    start=start,
                    end=time.time(),
                    uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                    packages={
                        k: metadata.version(k)
                        for k in ("torch", "transformers", "flash-attn")
                    },
                    trace_sha256=sha256(
                        (args.data / "trace.jsonl").read_bytes()
                    ).hexdigest(),
                )
                print(
                    json.dumps(record, separators=(",", ":"), allow_nan=False),
                    file=f,
                    flush=True,
                )
                print(arm, record["steps"], len(record["observations"]), flush=True)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
