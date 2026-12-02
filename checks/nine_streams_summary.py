"""Audit the complete per-stream and per-step trace, then compare matched trials."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.nine_streams import INPUT, MARKER, NEW_OUTPUT, OLD_COUNT, OLD_OUTPUT, ORDERS, POLICIES, observations, prompts, signature


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_cases(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def close(left, right):
    return math.isclose(left, right, abs_tol=1e-6)


def audit(cases):
    for r in cases:
        seed, scenario, policy = r["seed"], r["scenario"], r["policy"]
        src, new = prompts(seed)
        if scenario != "none":
            src.append(new[:INPUT[scenario]])
        streams, steps = r["streams"], r["steps"]
        marker = r["marker_ms"]
        check(len(src) == len(streams), "wrong number of streams")
        check(len(steps) > r["marker_next_step"] > 0, "missing steps")
        emitted = [[] for _ in src]
        check(steps[r["marker_next_step"]-1]["delivered_ms"] <= marker <=
              steps[r["marker_next_step"]]["select_ms"], "marker outside boundary")
        for i, row in enumerate(steps):
            labels = row["ids"]
            check(i == row["step"] and len(labels) == len(set(labels)), "duplicated batch id")
            check(row["select_ms"] <= row["selected_ms"] <= row["send_ms"] <= row["returned_ms"]
                  <= row["delivered_ms"], "invalid host clock order")
            if i:
                check(steps[i-1]["delivered_ms"] <= row["select_ms"], "overlapping controller steps")
            check(sum(row["scheduled_tokens"]) <= POLICIES[policy], "token budget exceeded")
            check(all(rid in labels for rid in row["emitted"]), "emitted without schedule")
            for rid in row["emitted"]:
                emitted[rid].append(row["delivered_ms"])
        for i, (s, ids) in enumerate(zip(streams, src)):
            check(s["id"] == i and s["input_sha256"] == signature(ids), "input mismatch")
            budget = OLD_OUTPUT if i < OLD_COUNT else NEW_OUTPUT
            check(s["input_tokens"] == len(ids) and len(s["token_ids"]) == len(s["token_ms"]) == budget,
                  "token count mismatch")
            check(s["token_ms"] == emitted[i], "event mismatch")
            if i < OLD_COUNT:
                fields = observations(s["token_ms"], marker)
                check(all(close(s[k], v) for k, v in fields.items()), "incumbent metrics mismatch")
        check(r["preemptions"] == 0, "page pressure changes this experiment")
        check(len({s["token_ms"][MARKER-1] for s in streams[:OLD_COUNT]}) == 1,
              "incumbents were not synchronized before injection")
        if scenario != "none":
            check(r["first_cached_new"] == 0 and close(r["summary"]["new_ttft_ms"], emitted[-1][0]-marker),
                  "cache hit or wrong TTFT")
            selected = next(row for row in steps if OLD_COUNT in row["ids"])
            check(close(r["summary"]["new_wait_ms"], selected["selected_ms"]-marker), "wrong wait")
        check(close(r["summary"]["crossing_ms"], median(s["crossing_ms"] for s in streams[:OLD_COUNT])),
              "wrong median crossing gap")
    measured = [r for r in cases if not r["warmup"]]
    for policy in {r["policy"] for r in measured}:
        subset = [r for r in measured if r["policy"] == policy]
        for trial in range(1, 7):
            rows = [r for r in subset if r["trial"] == trial]
            check(tuple(r["scenario"] for r in rows) == ORDERS[trial-1], "unbalanced/missing trial")
            check(all(r["seed"] == 290+trial for r in rows), "unpaired trial seed")
    return measured


def distribution(values):
    return dict(n=len(values), median=median(values), minimum=min(values), maximum=max(values),
                positive=sum(x > 0 for x in values))


def summarize(rows):
    index = {(r["policy"],r["trial"],r["scenario"]):r for r in rows}
    check(len(index) == len(rows), "duplicate measured cases")
    comparisons = []
    metrics = ("crossing_ms", "worst_after_marker_ms", "remaining_latency_ms",
               "incumbent_gap_violations", "new_wait_ms", "new_ttft_ms", "new_done_ms",
               "mixed_steps", "partial_steps")
    def compare(p, s, ref, ref_s):
        trial_rows = []
        for t in range(1, 7):
            a, b = index[p,t,s], index[ref,t,ref_s]
            values = {k:a["summary"][k]-b["summary"][k] for k in metrics
                      if a["summary"][k] is not None and b["summary"][k] is not None}
            a_streams, b_streams = a["streams"], b["streams"]
            differences = [i for i, (x, y) in enumerate(zip(a_streams, b_streams))
                           if x["input_sha256"] == y["input_sha256"] and x["token_ids"] != y["token_ids"]]
            trial_rows.append(dict(trial=t, seed=a["seed"], delta=values, differing_token_streams=differences))
        comparisons.append(dict(target=[p,s], reference=[ref,ref_s], trials=trial_rows,
                                differences={k:distribution([v["delta"][k] for v in trial_rows])
                                             for k in trial_rows[0]["delta"]}))
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    totals = {}
    for policy in policies:
        for scenario in INPUT:
            vals = [index[policy,t,scenario]["summary"] for t in range(1,7)]
            totals[policy+"/"+scenario] = {k:distribution([v[k] for v in vals]) for k in metrics
                                          if vals[0][k] is not None}
        compare(policy, "short", policy, "none")
        compare(policy, "long", policy, "none")
        compare(policy, "long", policy, "short")
    if "stock128" in policies and "mixed128" in policies:
        for scenario in INPUT:
            compare("mixed128", scenario, "stock128", scenario)
    # Pre-marker equality is checked before interpreting a timing delta after
    # insertion. BF16 may still choose different tokens later; retain those IDs.
    for r in rows:
        control = index[policies[0], r["trial"], "none"]
        for stream, reference in zip(r["streams"][:OLD_COUNT], control["streams"]):
            check(stream["input_sha256"] == reference["input_sha256"] and
                  stream["token_ids"][:MARKER] == reference["token_ids"][:MARKER],
                  "paired incumbent histories diverged before injection")
    return dict(measured=len(rows), scheduled_steps=sum(len(r["steps"]) for r in rows),
                per_policy=dict(Counter(r["policy"] for r in rows)), summaries=totals, paired=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, nargs="+")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    records = [row for path in args.raw for row in read_cases(path)]
    stats = summarize(audit(records))
    if args.output:
        args.output.write_text(json.dumps(stats, indent=2)+"\n", encoding="utf8")
    print("verified", len(records), "cases including warmup;", stats["measured"], "measured;",
          stats["scheduled_steps"], "measured steps")
    for key, group in stats["summaries"].items():
        print(key, *(round(group[k]["median"], 2) if k in group else None for k in
                     ("crossing_ms", "worst_after_marker_ms", "new_ttft_ms", "remaining_latency_ms",
                      "mixed_steps", "partial_steps")))


if __name__ == "__main__":
    main()
