"""Recompute the paired Qwen3-4B routing probe using only archived measurements."""

import csv
import gzip
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[1] / "results" / "routing-probe-4b"
BACKLOGS = (0, 1, 4, 8)
EXPECTED = set(product(range(1, 5), (17, 53), ("short", "long"), BACKLOGS))


def key(row):
    return int(row["trial"]), int(row["seed"]), row["shape"], int(row["backlog"])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw_cases():
    cases = {}
    with gzip.open(DATA / "cases.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            run = json.loads(line)
            tags = run["tags"]
            pair = key(tags)
            side = tags["side"]
            label = f"{pair} {side}"
            require(tags["model"] == "4B" and pair in EXPECTED, f"{label}: unexpected case")
            require(side in ("warm", "cold") and (pair, side) not in cases, f"{label}: invalid or duplicate arm")
            targets = [r for r in run["rows"] if r["cohort"] == "probe"]
            require(len(targets) == 1, f"{label}: expected one probe request")
            target = targets[0]
            warm = tags["warm_lane"]
            backlog = tags["backlog"]
            require(warm == (tags["trial"] - 1) % 2, f"{label}: wrong warm replica")
            expected_load = [0, 0]
            expected_load[warm] = backlog
            expected_cache = [False, False]
            expected_cache[warm] = True
            require(target["load"] == expected_load and target["cached"] == expected_cache,
                    f"{label}: unexpected outstanding requests or visible cache at arrival")
            lane, reused = (warm, 256) if side == "warm" else (1 - warm, 0)
            require(target["lane"] == lane and target["first_cached_tokens"] == reused,
                    f"{label}: actual replica or first-admission hit disagrees")
            require(target["arrival_ms"] == 304 and target["generated"] == 2,
                    f"{label}: unexpected arrival or output budget")
            require(0 <= target["wait_ms"] <= target["ttft_ms"] and math.isfinite(target["ttft_ms"]),
                    f"{label}: invalid timing")
            trace = [(r["id"], r["cohort"], r["arrival_ms"], r["input_tokens"], r["generated"])
                     for r in run["rows"]]
            cases[pair, side] = run["sha"], trace, tags, target
    require(len(cases) == 2 * len(EXPECTED), "incomplete raw replay grid")
    return cases


def verify_pair(row, pair, cases):
    warm_sha, warm_trace, warm_tags, warm = cases[pair, "warm"]
    cold_sha, cold_trace, cold_tags, cold = cases[pair, "cold"]
    require(warm_sha == cold_sha and warm_trace == cold_trace, f"{pair}: different input traces")
    require(int(row["id"]) == warm_tags["target_id"] == cold_tags["target_id"],
            f"{pair}: target IDs disagree")
    lane = warm_tags["warm_lane"]
    metadata = {
        "input_tokens": warm["input_tokens"], "warm_lane": lane,
        "warm_load_seen": warm["load"][lane], "cold_arm_warm_load": cold["load"][lane],
        "warm_cached": warm["first_cached_tokens"], "cold_cached": cold["first_cached_tokens"],
    }
    for name, measured in metadata.items():
        require(int(row[name]) == measured, f"{pair}: CSV {name} differs from raw replay")
    require(row["state_ok"] == row["hit_ok"] == "True", f"{pair}: CSV state or hit flag failed")

    for side, target in (("warm", warm), ("cold", cold)):
        for metric in ("ttft", "wait"):
            require(float(row[f"{side}_{metric}"]) == target[f"{metric}_ms"],
                    f"{pair}: CSV {side}_{metric} differs from raw replay")
    total = float(row["warm_ttft"]) - float(row["cold_ttft"])
    waiting = float(row["warm_wait"]) - float(row["cold_wait"])
    after_submit = total - waiting
    for name, value in (("dt", total), ("dwait", waiting), ("dafter", after_submit)):
        require(math.isclose(float(row[name]), value, rel_tol=0, abs_tol=1e-9),
                f"{pair}: archived {name} disagrees with measured times")
    return total, waiting, after_submit


def main():
    cases = raw_cases()
    seen = set()
    by_backlog = defaultdict(list)
    with (DATA / "probe-pairs.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            pair = key(row)
            require(row["model"] == "4B" and pair in EXPECTED and pair not in seen,
                    f"{pair}: unexpected or duplicate CSV pair")
            seen.add(pair)
            by_backlog[pair[-1]].append(verify_pair(row, pair, cases))
    require(seen == EXPECTED, f"missing CSV pairs: {sorted(EXPECTED - seen)}")

    print("Cache replica minus idle replica, paired medians (ms)")
    print("backlog  pairs  TTFT_ms  min_ms   max_ms  cache_faster  wait_ms  after_submit_ms")
    for backlog in BACKLOGS:
        pairs = by_backlog[backlog]
        ttft, wait, after = zip(*pairs)
        wins = sum(delta < 0 for delta in ttft)
        print(f"{backlog:7}  {len(pairs):5}  {median(ttft):+7.3f}  {min(ttft):+7.3f}  "
              f"{max(ttft):+7.3f}  {wins:12}  "
              f"{median(wait):+7.3f}  {median(after):+15.3f}")


if __name__ == "__main__":
    main()
