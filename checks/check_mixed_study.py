"""Independently recompute the decode-first 2 x 2 study from token crossings."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from experiments.replay import p95
from engine.workload import Request, fingerprint


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def close(actual, expected, field):
    if expected is None:
        check(actual is None, field)
    else:
        check(isinstance(actual, (int, float)) and math.isclose(actual, expected, abs_tol=1e-6), field)


def spread(values):
    return dict(values=values, median=median(values), minimum=min(values), maximum=max(values))


def reference_rows(records, trace, count):
    check([r["id"] for r in records] == list(range(count)), "reference coverage or identity")
    refs = {}
    for r in records:
        steps = r["steps"]
        check(len(steps) == trace[r["id"]].output_tokens, "reference length")
        for s in steps:
            ids, logits = s["ids"], s["logits"]
            check(len(set(ids)) == len(ids) == len(logits) == 5, "reference top-5 cardinality")
            check(all(map(math.isfinite, logits)) and logits == sorted(logits, reverse=True),
                  "reference top-5 scores")
            if s["token"] in ids:
                check(logits[ids.index(s["token"])] == logits[0], "reference token has non-maximal score")
        refs[r["id"]] = steps
    return refs


def compare_tokens(rows, ref_tokens, steps):
    differences = []
    exact_tokens = total_tokens = 0
    for rid, expected in ref_tokens.items():
        observed = rows[rid]["output_ids"]
        check(len(expected) == len(observed), "comparison length")
        equal = [a == b for a, b in zip(expected, observed)]
        exact_tokens += sum(equal)
        total_tokens += len(equal)
        if all(equal):
            continue
        i = equal.index(False)
        detail = dict(id=rid, first_step_one_based=i+1, expected=expected[i], actual=observed[i])
        # Reference scores are conditioned on the reference prefix. A baseline
        # may itself already have diverged; attaching its later scores is invalid.
        ref = steps.get(rid)
        if ref and expected[:i] == [s["token"] for s in ref[:i]]:
            s = ref[i]
            detail["reference_top5"] = list(zip(s["ids"], s["logits"]))
            detail["reference_token"] = s["token"]
            detail["ref_top1_top2_margin"] = s["logits"][0] - s["logits"][1]
            detail["actual_rank_in_ref_top5"] = s["ids"].index(observed[i])+1 if observed[i] in s["ids"] else None
        differences.append(detail)
    count = len(ref_tokens)
    return dict(exact_requests=count-len(differences), requests=count, exact_fraction=1-len(differences)/count,
                matching_positions=exact_tokens, positions=total_tokens, first_differences=differences)


def metrics(case, trace, limits):
    rows = case["rows"]
    check(len(rows) == len(trace), "incomplete case")
    ttfts, itls, max_gaps, cold_waits = [], [], [], []
    n_output = 0
    elapsed = 0
    counts = Counter()
    for r, q in zip(rows, trace):
        check(r["id"] == q.id and r["cohort"] == q.cohort and r["input_tokens"] == len(q.prompt),
              "request identity")
        close(r["arrival_ms"], q.arrival_ms, "arrival")
        t = r["token_times_ms"]
        check(len(t) == len(r["output_ids"]) == r["generated"] == q.output_tokens and bool(t), "output length")
        check(all(math.isfinite(x) for x in t) and t == sorted(t), "nonmonotonic event times")
        first = t[0] - q.arrival_ms
        gaps = [b-a for a, b in zip(t, t[1:])]
        worst = max(gaps, default=0.)
        check(math.isfinite(r["wait_ms"]) and 0 <= r["wait_ms"] <= first+1e-6, "wait outside TTFT")
        close(r["ttft_ms"], first, "request TTFT")
        close(r["max_gap_ms"], worst, "request max ITL")
        label = ("both" if worst > limits[1] else "ttft_only") if first > limits[0] else (
            "gap_only" if worst > limits[1] else "met")
        check(label == r["slo"], "SLO label")
        counts[label] += 1
        n_output += len(t)
        elapsed = max(elapsed, t[-1])
        ttfts.append(first)
        itls.extend(gaps)
        max_gaps.append(worst)
        if q.cohort == "cold":
            cold_waits.append(r["wait_ms"])
    check(elapsed > 0, "empty replay duration")
    data = dict(completed=len(rows), slo_met=counts["met"], elapsed_ms=elapsed,
                req_s=len(rows)*1000/elapsed, goodput_req_s=counts["met"]*1000/elapsed,
                ttft_p95_ms=p95(ttfts), itl_p95_ms=p95(itls), cold_wait_p95_ms=p95(cold_waits))
    for field, value in data.items():
        close(case["stats"][field], value, field)
    check(Counter(case["stats"]["slo_breakdown"]) == counts, "SLO totals")
    data.update(output_tokens_s=n_output*1000/elapsed, output_tokens=n_output,
                ttft_p50_ms=median(ttfts), itl_p50_ms=median(itls) if itls else None,
                request_max_itl_p95_ms=p95(max_gaps))
    return data


def inspect_monitor(folder, env):
    manifest = json.loads((folder/"monitor-result.json").read_text())
    samples = read_records(folder/"gpu.jsonl")
    check(manifest["ok"] and manifest["exit"] == 0, "GPU monitor or experiment failed")
    check(samples and manifest["uuid"] == env["gpu_mask"], "CUDA and monitor UUID differ")
    for s in samples:
        check(s["card"]["uuid"] == manifest["uuid"] and int(s["card"]["index"]) == manifest["device"],
              "monitor device changed")
        check(s["start"] <= s["end"], "reversed GPU sample")
    check(all(a["start"] <= b["start"] for a,b in zip(samples,samples[1:])), "nonmonotonic GPU samples")
    base = [s for s in samples if s["phase"] == "baseline"]
    run = [s for s in samples if s["phase"] == "run"]
    check(base and run, "GPU baseline or run samples missing")
    return run, dict(uuid=manifest["uuid"], index=manifest["device"], baseline_samples=len(base),
                     baseline_util_range=[min(int(s["card"]["utilization.gpu"]) for s in base),
                                          max(int(s["card"]["utilization.gpu"]) for s in base)],
                     baseline_external_samples=sum(s["external"] for s in base),
                     max_run_sample_start_gap_s=max((b["start"]-a["start"] for a,b in zip(run,run[1:])), default=None))


def case_monitor(case, run):
    samples = [s for s in run if s["start"] <= case["end"] and s["end"] >= case["start"]]
    foreign, unknown, ours = set(), set(), set()
    for s in samples:
        for p in s["processes"]:
            target = ours if p["ours"] else (unknown if p["group"] is None else foreign)
            target.add(p["pid"])
    fully_enclosed = run[0]["start"] <= case["start"] and run[-1]["end"] >= case["end"]
    if foreign:
        status = "foreign_compute_process_visible"
    elif not samples or not fully_enclosed or unknown or not ours:
        status = "insufficient"
    else:
        status = "no_foreign_compute_process_seen"
    return dict(status=status, samples=len(samples), bounded=fully_enclosed, worker_pids=sorted(ours),
                foreign_pids=sorted(foreign), unattributed_pids=sorted(unknown))


PAIRED = ("ttft_p95_ms", "itl_p95_ms", "request_max_itl_p95_ms", "goodput_req_s", "req_s",
          "output_tokens_s", "cold_wait_p95_ms", "slo_met")


def trial_comparisons(by_arm):
    summary, changes = {}, {}
    for k in PAIRED:
        if any(r["metrics"][k] is None for trials in by_arm.values() for r in trials):
            continue
        by_policy = {}
        for arm, trials in by_arm.items():
            summary.setdefault(arm, {})[k] = spread([t["metrics"][k] for t in trials])
        for policy in ("stock", "guarded"):
            base = by_arm[policy+"_original"]
            mixed = by_arm[policy+"_mixed"]
            by_policy[policy] = [m["metrics"][k]-b["metrics"][k] for b,m in zip(base,mixed)]
        by_policy["interaction_guarded_minus_stock"] = [g-s for s,g in zip(by_policy["stock"],by_policy["guarded"])]
        changes[k] = {key:spread(values) for key, values in by_policy.items()}
    return summary, changes


def audit(folder, monitor_dir):
    env = json.loads((folder/"environment.json").read_text())
    trace = [Request(**row) for row in read_records(folder/"trace.jsonl")]
    check(len(trace) == env["trace_count"] and [q.id for q in trace] == list(range(len(trace))),
          "trace identities")
    check(fingerprint(trace) == env["trace_sha256"], "trace hash")
    refs = reference_rows(read_records(folder/"reference.jsonl"), trace, env["reference_count"])
    reference = {rid:[s["token"] for s in steps] for rid, steps in refs.items()}
    cases = read_records(folder/"cases.jsonl")
    schedule = [[0,1,3,2], [1,2,0,3], [2,3,1,0], [3,0,2,1]]
    arms = ["stock_original", "stock_mixed", "guarded_original", "guarded_mixed"]
    observed_order = [(c["trial"], c["policy"]+("_mixed" if c["mixed"] else "_original")) for c in cases]
    check(observed_order == [(t,arms[a]) for t, order in enumerate(schedule,1) for a in order],
          "incomplete, reordered or duplicate arms")
    run, monitor = inspect_monitor(monitor_dir, env)
    originals = {(c["trial"],c["policy"]): {r["id"]:r["output_ids"] for r in c["rows"]} for c in cases if not c["mixed"]}
    by_arm = {arm:[] for arm in arms}
    for (_, arm), c in zip(observed_order, cases):
        data = metrics(c, trace, (250,100))
        check(c["end"] >= c["start"] and c["stats"]["admission"] == c["policy"], "arm metadata")
        rec = dict(trial=c["trial"], metrics=data, start=c["start"], end=c["end"],
                   monitor=case_monitor(c, run), versus_full_recompute=compare_tokens(c["rows"],reference,refs))
        if c["mixed"]:
            stats = c["stats"]
            check(stats["chunk_budget"] == env["budget"] and stats["max_scheduled_tokens"] <= env["budget"],
                  "mixed budget violation")
            fields = ("mixed_batches", "mixed_decode_tokens", "mixed_prefill_tokens", "partial_prefill_chunks",
                      "max_scheduled_tokens", "preemptions", "recomputed_tokens")
            rec["scheduler"] = {k:stats[k] for k in fields}
            rec["versus_same_admission_original"] = compare_tokens(c["rows"],originals[c["trial"],c["policy"]],refs)
        else:
            rec["scheduler"] = {k:c["stats"][k] for k in ("preemptions", "recomputed_tokens")}
        by_arm[arm].append(rec)
    summary, changes = trial_comparisons(by_arm)
    return dict(model=env["model"], seed=env["seed"], target_rps=env["target_rps"], pages=env["pages"],
                budget=env["budget"], packages=env["packages"], trace_sha256=env["trace_sha256"],
                trace_count=len(trace), reference_count=len(refs),
                thresholds_ms=dict(ttft=250, any_inter_token_gap=100), monitor=monitor,
                arms=by_arm, four_trial_summaries=summary, paired_mixed_minus_original=changes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--monitor-dir", type=Path)
    p.add_argument("--output", type=Path, help="default: FOLDER/audit-summary.json")
    args = p.parse_args()
    monitor = args.monitor_dir or (args.folder if (args.folder/"gpu.jsonl").exists() else args.folder.parent)
    report = audit(args.folder, monitor)
    path = args.output or args.folder/"audit-summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(f"Verified 16 arms, {report['trace_count']} requests per arm, {report['reference_count']} references: {path}")


if __name__ == "__main__":
    main()
