"""Independently reconstruct 1P1D trials from token events and process-attributed snapshots."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median


def read_lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def quantile(values, p):
    return sorted(values)[math.ceil(len(values)*p)-1]


def make_stats(case, jobs, bytes_per_token):
    sequences, task_tables = {}, []
    latencies, gaps, first_gaps, average_periods, exports, imports = [], [], [], [], [], []
    assert len(case["rows"]) == len(jobs)
    tasks = case["steps"]
    start, end = case["start_ns"], case["end_ns"]
    for job, row in zip(jobs, case["rows"], strict=True):
        rid, n = job["id"], len(job["prompt"])
        events = row["events"]
        assert rid == row["id"] and row["prompt_tokens"] == n
        assert [e["index"] for e in events] == list(range(job["outputs"]))
        assert all(e["id"] == rid and start <= e["emitted_ns"] <= e["received_ns"] <= end for e in events)
        times = [(e["received_ns"]-start)/1e6 for e in events]
        assert times == sorted(times)
        latencies.append(times[0])
        periods = [b-a for a,b in zip(times,times[1:])]
        first_gaps.append(periods[0])
        average_periods.append(mean(periods))
        gaps.extend(periods)
        sequences[rid] = [e["token"] for e in events]
        stages = [s for s in tasks if s["id"] == rid]
        assert all(start <= s["start_ns"] <= s["end_ns"] <= end for s in stages)
        if case["mode"] == "pd":
            source, target = stages
            assert (source["role"], source["worker"], target["role"], target["worker"]) == ("prefill",0,"decode",1)
            assert source["end_ns"] <= target["start_ns"] and source["slot"] == target["slot"]
            assert [e["worker"] for e in events] == [0]+[1]*(len(events)-1)
            assert source["first"] == events[0].get("reference",events[0]["token"])
            out, inc = source["transfer"], target["transfer"]
            assert out["direction"] == "export" and inc["direction"] == "import"
            assert out["bytes"] == inc["bytes"] == n * bytes_per_token
            for table in (out["table"], inc["table"]):
                assert len(table) == len(set(table)) == (n+255)//256
                assert all(0 <= page < 4 for page in table)
            assert out["table"] != inc["table"]
            exports.append(out["ms"])
            imports.append(inc["ms"])
            if case["audit"]:
                assert out["sha256"] == inc["sha256"]
                task_tables.append(dict(id=rid, length=n, source=out["table"], destination=inc["table"],
                                        bytes=inc["bytes"], sha256=inc["sha256"]))
        else:
            stage, = stages
            assert stage["role"] == "full" and stage["transfer"] is None
            assert {e["worker"] for e in events} == {stage["worker"]}
    assert sum(len(j["prompt"]) for j in jobs) > 0
    elapsed = (end-start)/1e9
    stats = dict(ttft_p50_ms=median(latencies),ttft_p95_ms=quantile(latencies,0.95),
                 tpot_mean_ms=mean(average_periods),tpot_p95_ms=quantile(average_periods,0.95),
                 itl_p95_ms=quantile(gaps,0.95), first_itl_p50_ms=median(first_gaps), req_s=len(jobs)/elapsed,
                 output_tokens_s=sum(j["outputs"] for j in jobs)/elapsed)
    for device in (0,1):
        local = sorted((s["start_ns"],s["end_ns"]) for s in tasks if s["worker"] == device)
        assert all(a[1] <= b[0] for a,b in zip(local,local[1:]))
        stats[f"worker_{device}_occupied_pct"] = 100*sum(stop-start for start,stop in local)/(end-start)
    if exports:
        stats.update(export_mean_ms=mean(exports),import_mean_ms=mean(imports),
                     handoff_mean_ms=mean(exports)+mean(imports),
                     kv_payload_bytes=sum(len(j["prompt"]) for j in jobs)*bytes_per_token)
    return stats, sequences, task_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = args.archive
    env = json.loads((root/"data/environment.json").read_text())
    assert env["upstream"] == "bb823b3e06983d71485a8e1f23715ebd87d98ef8"
    from experiments.pd_study import workload
    traces = json.loads((root/"data/trace.json").read_text())
    assert traces == {k:workload(k,env["count"],s) for k,s in [("input_heavy",117),("output_heavy",171)]}
    raw = read_lines(root/"data/cases.jsonl")
    samples = read_lines(root/"gpu.jsonl")
    baseline = [s for s in samples if s["phase"] == "baseline"]
    assert len(baseline) == 15 and samples[:15] == baseline
    assert not any(s["external"] for s in samples) and (root/"OK").exists()
    ids = env["mask"].split(",")
    assert len(ids) == 2
    for sample in samples:
        cards = sorted((c for c in sample["cards"] if c["uuid"] in ids),key=lambda c:int(c["index"]))
        assert [c["uuid"] for c in cards] == ids and [c["index"] for c in cards] == ["0","1"]
        assert all(p["ours"] is True for p in sample["compute"] if p["gpu_uuid"] in ids)
        if sample["phase"] == "baseline":
            assert all(int(c["utilization.gpu"]) == 0 for c in cards)
            assert not any(p["gpu_uuid"] in ids for p in sample["compute"])
    assert all(c["dtype"] == "torch.bfloat16" for c in env["cards"])
    kv, layers, _, _, heads, dimension = env["cards"][0]["cache_shape"]
    bpt = kv*layers*heads*dimension*2
    assert all(c["slot_bytes"] == 1024*bpt for c in env["cards"])
    audit, rounds, outputs, seen, fixed, predictions = [], [], {}, Counter(), {}, {}
    for case in raw:
        phase, profile, mode, trial = [case[k] for k in ("phase","profile","mode","trial")]
        seen[(phase, profile, mode, trial)] += 1
        jobs = workload("boundary",3,911) if phase == "audit" else traces[profile]
        stats, seqs, tables = make_stats(case,jobs[:3] if phase=="warmup" else jobs,bpt)
        if phase == "audit":
            events = [e for r in case["rows"] for e in r["events"]]
            fixed[mode] = [(e["id"],e["index"],e["reference"]) for e in events]
            predictions[mode] = [e["token"] for e in events]
            diverged = [dict(id=e["id"],output_number=e["index"]+1,token=e["token"],
                             reference=e["reference"],reference_gap=e["reference_gap"])
                        for e in events if e["token"] != e["reference"]]
            audit.append(dict(mode=mode, positions=len(events), matches=sum(e["token"]==e["reference"] for e in events),
                              min_cosine=min(e["cosine"] for e in events), differences=diverged, pages=tables))
        if phase == "measure":
            assert samples[0]["start"] <= case["wall_start"] <= case["wall_end"] <= samples[-1]["end"]
            window = [s for s in samples if case["wall_start"] <= s["start"] and s["end"] <= case["wall_end"]]
            util = [[int(next(c for c in s["cards"] if c["uuid"] == gpu)["utilization.gpu"]) for s in window]
                    for gpu in ids]
            stats.update(gpu_samples=len(window), gpu_mean_util_pct=[mean(v) if v else None for v in util])
            rounds.append(dict(profile=profile, mode=mode, trial=trial, stats=stats))
            outputs[profile,mode,trial] = seqs
    assert set(fixed) == {"pd","replicas"} and fixed["pd"] == fixed["replicas"]
    fixed_matches = sum(a==b for a,b in zip(predictions["pd"],predictions["replicas"],strict=True))
    assert all(v == 1 for v in seen.values())
    expected = {("audit","boundary",m,0) for m in fixed}
    expected |= {("warmup",p,m,0) for p in traces for m in fixed}
    expected |= {("measure",p,m,t) for p in traces for m in fixed for t in range(1,env["pairs"]+1)}
    assert set(seen) == expected
    matches, differences = {}, []
    for profile in traces:
        for trial in range(1,env["pairs"]+1):
            a,b = (outputs[profile,m,trial] for m in ("replicas","pd"))
            matches[f"{profile}/{trial}"] = sum(a[i]==b[i] for i in a)
            for rid in a:
                index = next((i for i,(x,y) in enumerate(zip(a[rid],b[rid],strict=True)) if x!=y),None)
                if index is not None:
                    differences.append(dict(profile=profile,trial=trial,id=rid,output_number=index+1,
                                            replicas=a[rid][index],pd=b[rid][index]))
    paired, utilization = {}, {}
    for profile in traces:
        ordered = {m:sorted((r for r in rounds if r["profile"]==profile and r["mode"]==m),
                            key=lambda r:r["trial"]) for m in fixed}
        paired[profile] = {}
        for key in ("ttft_p95_ms","tpot_mean_ms","itl_p95_ms","output_tokens_s"):
            diff = [b["stats"][key]-a["stats"][key] for a,b in zip(ordered["replicas"],ordered["pd"],strict=True)]
            paired[profile][key] = dict(values=diff,median=median(diff),min=min(diff),max=max(diff))
        for mode, values in ordered.items():
            count = sum(r["stats"]["gpu_samples"] for r in values)
            weighted = [sum((r["stats"]["gpu_mean_util_pct"][i] or 0)*r["stats"]["gpu_samples"] for r in values)
                        for i in (0,1)]
            utilization[f"{profile}/{mode}"] = dict(samples=count, mean_pct=[s/count if count else None for s in weighted])
    report = dict(baseline_samples=len(baseline),sample_count=len(samples),bytes_per_token=bpt,
                  max_sample_start_gap_s=max(b["start"]-a["start"] for a,b in zip(samples,samples[1:])),
                  audit=audit, matched_fixed_history_positions=fixed_matches,
                  matched_full_outputs=matches, first_output_differences=differences,
                  paired_pd_minus_replicas=paired,gpu_utilization=utilization,rounds=rounds)
    (root/"summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print("Verified", len(rounds), "measured conditions;", len(raw), "including warmup and audit")
    for profile in traces:
        for mode in fixed:
            r = [r["stats"] for r in rounds if r["profile"]==profile and r["mode"]==mode]
            print(profile, mode, {k:round(median(x[k] for x in r),3) for k in r[0] if k != "gpu_mean_util_pct"})
    print("Full generation matches:",matches)


if __name__ == "__main__":
    main()
