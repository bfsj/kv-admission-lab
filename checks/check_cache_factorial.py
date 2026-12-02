"""Recompute the factorial and nine-stream diagnostics from recorded GPU rows."""

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

from checks.check_mixed_study import reference_rows
from engine.workload import Request, fingerprint


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def percentile(values, percent):
    return sorted(values)[math.ceil(percent * len(values) / 100) - 1]


def span(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def check_monitor(root, windows, gpu_mask):
    samples = read(root/"gpu.jsonl")
    manifest = json.loads((root/"monitor-result.json").read_text())
    require(manifest["ok"] and manifest["exit"] == 0 and gpu_mask == manifest["uuid"], "incomplete GPU run or wrong device")
    baseline = [s for s in samples if s["phase"] == "baseline"]
    require(len(baseline) == 15 and all(int(s["card"]["utilization.gpu"]) == 0 and
            not s["processes"] for s in baseline), "idle baseline")
    require(all(s["card"]["uuid"] == manifest["uuid"] and not s["external"] for s in samples), "GPU identity/load")
    run = [s for s in samples if s["phase"] == "run"]
    for s in run:
        require(int(s["card"]["index"]) == manifest["device"] and
                all(p["ours"] and p["group"] == manifest["process_group"] for p in s["processes"]),
                "unattributed compute process")
    require(all(run[0]["start"] <= c["start"] < c["end"] <= run[-1]["end"] for _,c in windows),
            "GPU samples do not span all cases")
    case_counts = []
    for kind, case in windows:
        inside = [s for s in run if case["start"] <= s["start"] <= case["end"]]
        case_counts.append(dict(kind=kind, trial=case.get("trial", 0), arm=case["arm"],
                                incoming=case.get("incoming"), samples=len(inside),
                                with_compute_pid=sum(bool(s["processes"]) for s in inside)))
    return dict(uuid=manifest["uuid"], samples=len(samples), idle_samples=len(baseline),
                per_case_samples=case_counts,
                max_interval_s=max(b["start"]-a["start"] for a,b in zip(run,run[1:])))


def page_evidence(case):
    """Match each CPU first admission to the completed worker launch for that request."""
    probes = case["worker_page_checks"]
    rows = case["rows"]
    require(Counter(p["id"] for p in probes) == Counter(r["id"] for r in rows),
            "a request has a duplicate or missing worker page record")
    by_id = {p["id"]: p for p in probes}
    for row in rows:
        p = by_id[row["id"]]
        require(0 <= p["step"] < case["steps"] and p["physical_pages"] == row["first_page_ids"]
                and p["cached_tokens"] == 256 * len(p["physical_pages"]), "first-admission worker mismatch")


def ticket_metrics(case, trace, gold):
    rows = case["rows"]
    page_evidence(case)
    require([r["id"] for r in rows] == list(range(len(trace))), "row identity")
    ttfts, means, all_gaps, hits, mismatch = [], [], [], [], []
    for r, request in zip(rows, trace, strict=True):
        t, output = r["token_ms"], r["tokens"]
        require(len(output) == len(t) == request.output_tokens and r["cohort"] == request.cohort and
                r["arrival_ms"] == request.arrival_ms and t[0] >= request.arrival_ms, "timing/output metadata")
        gaps = [b-a for a,b in zip(t,t[1:])]
        require(all(g > 0 and math.isfinite(g) for g in gaps), "incomplete or unordered stream")
        ttfts.append(t[0]-r["arrival_ms"])
        means.append(sum(gaps)/len(gaps))
        all_gaps.extend(gaps)
        pages = r["first_page_ids"]
        require(len(set(pages)) == len(pages) and all(0 <= p < 16 for p in pages), "bad page table")
        require((not pages or case["arm"][2]) and len(pages)*256 < len(request.prompt), "invalid prefix reuse")
        hits.append(len(pages))
        expected = gold[r["id"]]
        if output != expected:
            i = next(i for i,(a,b) in enumerate(zip(output,expected,strict=True)) if a != b)
            mismatch.append(dict(id=r["id"], pos=i+1, observed=output[i], expected=expected[i]))
    elapsed = max(r["token_ms"][-1] for r in rows)/1000
    require(len(case["preempted_ids"]) <= case["preemptions"] and set(case["preempted_ids"]) <= set(gold),
            "preemption counts")
    return dict(ttft_p95_ms=percentile(ttfts,95), ttft_p99_ms=percentile(ttfts,99),
                hot_ttft_p95_ms=percentile([t for t,r in zip(ttfts,rows) if r["cohort"] == "hot"],95),
                cold_ttft_p95_ms=percentile([t for t,r in zip(ttfts,rows) if r["cohort"] == "cold"],95),
                request_tpot_p50_ms=median(means), request_tpot_p95_ms=percentile(means,95),
                itl_p95_ms=percentile(all_gaps,95), output_tokens_s=sum(len(r["tokens"]) for r in rows)/elapsed,
                requests_s=len(rows)/elapsed, first_hit_requests=sum(n>0 for n in hits),
                first_hit_pages=sum(hits), preemptions=case["preemptions"],
                preempted_request_fraction=len(case["preempted_ids"])/len(rows),
                exact_sequences=len(rows)-len(mismatch)), mismatch


def audit(data):
    env = json.loads((data/"environment.json").read_text())
    trace = [Request(**r) for r in read(data/"trace.jsonl")]
    require(fingerprint(trace) == env["trace_sha256"], "trace changed")
    reference = reference_rows(read(data/"reference.jsonl"), trace, len(trace))
    gold = {rid:[s["token"] for s in steps] for rid,steps in reference.items()}
    require(list(gold) == list(range(len(trace))), "reference coverage")
    arms = set(product((128,512),(False,True),(False,True)))
    tickets, boundaries, warmup = (read(data/name) for name in ("cases.jsonl","boundaries.jsonl","warmup.jsonl"))
    trials = range(1, env["trials"]+1)
    keys = {(t,a) for t in trials for a in arms}
    indexed = {(c["trial"],tuple(c["arm"])):c for c in tickets}
    require(set(indexed) == keys and len(tickets) == len(keys), "factorial coverage")
    require(len(warmup) == len(arms) and {tuple(c["arm"]) for c in warmup} == arms, "unwarmed arm")
    for c in warmup:
        page_evidence(c)
    metrics, differences = {}, []
    for k,c in indexed.items():
        metrics[k], diff = ticket_metrics(c,trace,gold)
        # Up to the first different token both runs consumed exactly the same history.
        for row in diff:
            step = reference[row["id"]][row["pos"]-1]
            candidates = dict(zip(step["ids"], step["logits"], strict=True))
            row["ref_top1_top2_gap"] = step["logits"][0] - step["logits"][1]
            row["observed_in_ref_top5"] = row["observed"] in candidates
            row["ref_score_deficit"] = (step["logits"][0] - candidates[row["observed"]]
                                        if row["observed_in_ref_top5"] else None)
        differences.append(dict(trial=k[0], arm=k[1], first_divergences=diff))
    bounds = {(c["trial"],tuple(c["arm"]),c["incoming"]):c for c in boundaries}
    require(set(bounds) == {(t,a,i) for t,a in keys for i in (False,True)} and
            len(bounds)==len(keys)*2, "injection coverage")
    boundary = {}
    for t,a in sorted(keys):
        none, incoming = [bounds[t,a,i] for i in (False,True)]
        observed = []
        for c in (none,incoming):
            page_evidence(c)
            require(len(c["rows"]) == 9 + int(c["incoming"]) and
                    len(c["worker_page_checks"]) == len(c["rows"]), "boundary worker checks")
            for r,probe in zip(sorted(c["rows"],key=lambda x:x["id"]),
                               sorted(c["worker_page_checks"],key=lambda x:x["id"]),strict=True):
                require(r["id"]==probe["id"] and r["first_page_ids"]==probe["physical_pages"] and
                        probe["cached_tokens"] == (512 if a[2] and r["id"]==9 else 0), "CUDA prefix length/page IDs")
            for r in c["rows"][:9]:
                require(len(r["tokens"])==len(r["token_ms"])==24 and
                        r["token_ms"][7]<=c["marker_ms"]<r["token_ms"][8], "nine-stream injection boundary")
            observed.append([r["token_ms"][8]-r["token_ms"][7] for r in c["rows"][:9]])
        require(all(x["tokens"][:8]==y["tokens"][:8] for x,y in zip(none["rows"][:9], incoming["rows"][:9])),
                "histories differ before injection")
        deltas=[b-a for a,b in zip(*observed,strict=True)]
        boundary[t,a]=dict(incumbent_extra_ms=median(deltas), worst_extra_ms=max(deltas),
                           incoming_ttft_ms=incoming["rows"][9]["token_ms"][0]-incoming["marker_ms"])
    summaries = []
    for arm in sorted(arms):
        summaries.append(dict(arm=arm, tickets={k:span([metrics[t,arm][k] for t in trials]) for k in metrics[1,arm]},
                              boundary={k:span([boundary[t,arm][k] for t in trials]) for k in boundary[1,arm]}))
    cache_effect=[]
    for budget,mixed in product((128,512),(False,True)):
        off,on=(budget,mixed,False),(budget,mixed,True)
        cache_effect.append(dict(budget=budget,mixed=mixed,
                                 paired={k:span([metrics[t,on][k]-metrics[t,off][k] for t in trials])
                                         for k in metrics[1,on]}))
    cross_arm = []
    for t, budget in product(trials, (128, 512)):
        for share in (False,True):
            baseline = indexed[t,(budget,False,share)]["rows"]
            mixed = indexed[t,(budget,True,share)]["rows"]
            cross_arm.append(dict(trial=t,budget=budget,prefix_cache=share,
                                  same_output=sum(a["tokens"]==b["tokens"] for a,b in zip(baseline,mixed,strict=True))))
    schedule_effect = []
    for budget, share in product((128,512),(False,True)):
        stock, mixed = (budget,False,share), (budget,True,share)
        schedule_effect.append(dict(budget=budget,prefix_cache=share,
                    paired={k:span([metrics[t,mixed][k]-metrics[t,stock][k] for t in trials])
                           for k in metrics[1,stock]},
                    boundary={k:span([boundary[t,mixed][k]-boundary[t,stock][k] for t in trials])
                              for k in boundary[1,stock]}))
    windows = [(name,c) for name,group in (("tickets",tickets),("boundary",boundaries),("warmup",warmup)) for c in group]
    return dict(requests=len(trace), trials=env["trials"], trace_sha256=env["trace_sha256"],
                monitor=check_monitor(data.parent, windows, env["mask"]), summaries=summaries,
                cache_on_minus_off=cache_effect, raw_metrics=[dict(trial=t,arm=a,**m) for (t,a),m in metrics.items()],
                mixed_minus_original=schedule_effect, original_vs_mixed_outputs=cross_arm,
                output_checks=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    result=audit(args.data)
    (args.data.parent/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for s in result["summaries"]:
        print(s["arm"], {k:round(v["median"],2) for k,v in s["tickets"].items()})
