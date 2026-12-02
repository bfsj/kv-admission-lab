"""Recompute eight paired ticket rounds from two separately monitored GPU windows."""

import argparse
import csv
import hashlib
import json
from itertools import combinations, product
from pathlib import Path
from zipfile import ZipFile

from checks.check_cache_factorial import check_monitor, page_evidence, read, require, span, ticket_metrics
from checks.check_mixed_study import reference_rows
from engine.workload import Request, fingerprint


ARMS = list(product((128, 512), (False, True), (False, True)))
ROOT = Path(__file__).resolve().parents[1]


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def arm_label(arm):
    budget, mixed, shared = arm
    return f"{budget}-{'mixed' if mixed else 'original'}-{'shared' if shared else 'private'}"


def verify_raw(folder, required):
    digests = {}
    for line in (folder / "remote-sha256.txt").read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        require(name not in digests and name in required, "unexpected checksum name")
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest,
                f"raw file checksum mismatch: {name}")
        digests[name] = digest
    require(set(digests) == required, "raw checksum coverage")


def verify_rounds(cases, rounds):
    expected = []
    for t in rounds:
        start = 2 * ((t - 1) // 2)
        order = ARMS[start:] + ARMS[:start]
        for arm in order if t % 2 else reversed(order):
            expected.append((t, arm))
    require([(c["trial"], tuple(c["arm"])) for c in cases] == expected,
            "rounds are incomplete, duplicated, or in a different arm order")


def load_window(folder, rounds, env, trace, gold):
    data = folder / "data"
    saved_trace = [Request(**r) for r in read(data / "trace.jsonl")]
    require(saved_trace == trace and fingerprint(saved_trace) == env["trace_sha256"],
            "input trace differs between windows")
    cases = read(data / "cases.jsonl")
    verify_rounds(cases, rounds)
    warm = read(data / "warmup.jsonl")
    require([tuple(c["arm"]) for c in warm] == ARMS, "missing warm-up arm")
    for case in warm:
        require(len(case["rows"]) == 8, "unexpected warm-up size")
        page_evidence(case)
    intervals = [("warmup", c) for c in warm] + [("tickets", c) for c in cases]
    monitor = check_monitor(folder, intervals, env["mask"])
    unattributed = [s for s in read(folder / "gpu.jsonl")
                    if s["phase"] == "run" and int(s["card"]["utilization.gpu"]) > 0 and not s["processes"]]
    monitor["busy_samples_without_visible_compute_pid"] = [
        dict(start=s["start"], end=s["end"], utilization_pct=int(s["card"]["utilization.gpu"]),
             overlapping_cases=[dict(kind=kind, trial=c.get("trial", 0), arm=c["arm"])
                                for kind, c in intervals if s["start"] <= c["end"] and s["end"] >= c["start"]])
        for s in unattributed]
    measured = [w for w in monitor["per_case_samples"] if w["kind"] == "tickets"]
    require(all(w["with_compute_pid"] > 0 for w in measured), "unobserved formal GPU window")
    by_case = {}
    stats = {}
    for case in cases:
        key = case["trial"], tuple(case["arm"])
        stats[key], _ = ticket_metrics(case, trace, gold)
        by_case[key] = [row["tokens"] for row in case["rows"]]
    return by_case, stats, monitor


def sequence_matches(left, right):
    return sum(a == b for a, b in zip(left, right, strict=True))


def per_trial_and_self_comparisons(outputs, metrics):
    trial_rows, self_pairs = [], []
    profiles = {}
    for arm in ARMS:
        label = arm_label(arm)
        samples = [metrics[t, arm] for t in range(1, 9)]
        profiles[label] = {key: span([row[key] for row in samples]) for key in samples[0]}
        for t, row in enumerate(samples, 1):
            trial_rows.append(dict(trial=t, window=1 if t <= 4 else 2, arm=label, **row))
        for a, b in combinations(range(1, 9), 2):
            left, right = outputs[a, arm], outputs[b, arm]
            differences = [i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y]
            self_pairs.append(dict(arm=label, round_a=a, round_b=b, exact=len(left)-len(differences),
                                   differing_ids=" ".join(map(str, differences))))
    return profiles, trial_rows, self_pairs


def between_schedulers(outputs, metrics):
    deltas, summary = [], {}
    for budget, shared in product((128, 512), (False, True)):
        original = budget, False, shared
        mixed = budget, True, shared
        pairs = []
        for trial in range(1, 9):
            a, b = metrics[trial, original], metrics[trial, mixed]
            delta = dict(trial=trial, budget=budget, shared=shared,
                         p95_ms=b["ttft_p95_ms"] - a["ttft_p95_ms"],
                         p99_ms=b["ttft_p99_ms"] - a["ttft_p99_ms"],
                         output_tokens_s=b["output_tokens_s"]-a["output_tokens_s"],
                         exact=sequence_matches(outputs[trial, original], outputs[trial, mixed]))
            deltas.append(delta)
            pairs.append(delta)
        summary[arm_label(mixed)] = {
            "mixed_minus_original": {key: span([x[key] for x in pairs]) for key in
                                     ("p95_ms", "p99_ms", "output_tokens_s", "exact")},
            "rounds_with_lower_p95": sum(x["p95_ms"] < 0 for x in pairs),
            "rounds_with_lower_p99": sum(x["p99_ms"] < 0 for x in pairs),
            "rounds_with_higher_throughput": sum(x["output_tokens_s"] > 0 for x in pairs)}
    return summary, deltas


def effect_of_prefix_cache(metrics):
    effects = {}
    for budget, mixed in product((128, 512), (False, True)):
        off, on = (budget, mixed, False), (budget, mixed, True)
        paired = [{
            key: metrics[trial, on][key] - metrics[trial, off][key]
            for key in ("ttft_p95_ms", "ttft_p99_ms", "output_tokens_s", "first_hit_pages")
        } for trial in range(1, 9)]
        effects[arm_label(on)] = {
            "paired": {key: span([row[key] for row in paired]) for key in paired[0]},
            "rounds_with_lower_p95": sum(row["ttft_p95_ms"] < 0 for row in paired)}
    return effects


def audit(original, repeat):
    raw = {"data/trace.jsonl", "data/cases.jsonl", "data/environment.json", "data/warmup.jsonl",
           "run.log", "monitor-result.json", "gpu.jsonl"}
    verify_raw(original, raw | {"data/boundaries.jsonl", "data/reference.jsonl"})
    verify_raw(repeat, raw)
    baseline = json_file(original / "data/environment.json")
    new = json_file(repeat / "data/environment.json")
    reproduction = json_file(original / "reproduction.json")
    for key in ("trace_sha256", "seed", "rate", "page_tokens", "pages", "max_seqs", "packages", "mask"):
        require(baseline[key] == new[key], f"changed {key}")
    for key in ("source_sha256", "model_config_sha256", "upstream_commit", "python", "host"):
        require(reproduction[key] == new[key], f"changed {key}")
    with ZipFile(original / "measured-sources.zip") as archive:
        for name, digest in reproduction["source_sha256"].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest, f"source checksum: {name}")
    # Normalize text-only line endings on checkout. The binary source archive is authoritative.
    driver = (repeat / "repeat_tickets.py").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(driver).hexdigest() == new["driver_sha256"], "repeat driver hash")
    require(new["rounds"] == [5, 6, 7, 8] and baseline["trials"] == 4 and new["max_model_len"] == 1024
            and new["budgets"] == [128, 512] and list(map(tuple, baseline["arms"])) == ARMS,
            "incompatible settings")
    trace = [Request(**r) for r in read(original / "data/trace.jsonl")]
    require(len(trace) == 128 and [r.id for r in trace] == list(range(128)), "trace request identities")
    require(len({tuple(r.prompt) for r in trace}) == 128 and sum(r.output_tokens for r in trace) == 2624,
            "trace distinct prompts or output budget changed")
    refs = reference_rows(read(original / "data/reference.jsonl"), trace, 128)
    gold = {rid: [s["token"] for s in rows] for rid, rows in refs.items()}
    first, first_metrics, m1 = load_window(original, range(1, 5), baseline, trace, gold)
    second, second_metrics, m2 = load_window(repeat, range(5, 9), new, trace, gold)
    require(m1["uuid"] == m2["uuid"], "different physical devices")
    outputs, metrics = first | second, first_metrics | second_metrics
    profiles, trial_rows, self_pairs = per_trial_and_self_comparisons(outputs, metrics)
    paired, deltas = between_schedulers(outputs, metrics)
    by_arm = {arm_label(arm): span([x["exact"] for x in self_pairs if x["arm"] == arm_label(arm)])
              for arm in ARMS}
    result = dict(trace_sha256=baseline["trace_sha256"], requests=128, cases=len(metrics),
                  same_trace_observations=len(metrics)*128, arm_profiles=profiles, paired=paired,
                  cache_on_minus_off=effect_of_prefix_cache(metrics), self_comparisons=by_arm,
                  monitor_windows=[m1, m2])
    return result, trial_rows, deltas, self_pairs


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=ROOT/"results/cache-v2")
    p.add_argument("--repeat", type=Path, default=ROOT/"results/cache-v2-repeat")
    p.add_argument("--write", action="store_true", help="regenerate summary.json and the three CSV tables")
    args = p.parse_args()
    results, trials, deltas, self_pairs = audit(args.original, args.repeat)
    if args.write:
        (args.repeat/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n",
                                                encoding="utf8")
        write_csv(args.repeat/"rounds.csv", trials)
        write_csv(args.repeat/"paired.csv", deltas)
        write_csv(args.repeat/"self-pairs.csv", self_pairs)
    print(f"Validated {results['cases']} ticket runs, {results['requests']} unique tickets, "
          f"{len(self_pairs)} same-policy round pairs and two monitored device windows.")
    for label in ("128-original-shared", "128-mixed-shared"):
        row = results["arm_profiles"][label]
        print(label, "TTFT P95 ms", row["ttft_p95_ms"], "output tokens/s", row["output_tokens_s"],
              "same-policy exact out of 128", results["self_comparisons"][label])


if __name__ == "__main__":
    main()
