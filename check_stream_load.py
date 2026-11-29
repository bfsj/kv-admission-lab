"""Recompute HTTP burst summaries and check the matching GPU observation window."""

import argparse
import gzip
import json
import math
from datetime import datetime
from pathlib import Path


def read(directory, name):
    path = directory / name
    if path.is_file():
        return path.read_text(encoding="utf8")
    with gzip.open(directory / (name + ".gz"), "rt", encoding="utf8") as fp:
        return fp.read()


def monitored_samples(directory):
    watch = json.loads(read(directory, "monitor-result.json"))
    gpu = [json.loads(line) for line in read(directory, "gpu.jsonl").splitlines()]
    env = json.loads(read(directory, "environment.json"))
    baseline = [x for x in gpu if x["phase"] == "baseline"]
    runtime = [x for x in gpu if x["phase"] == "run"]
    if (not watch["ok"] or len(baseline) < 15 or not runtime or
            any(x["external"] or x["card"]["uuid"] != env["device"] for x in gpu) or
            any(int(x["card"]["utilization.gpu"]) for x in baseline)):
        raise ValueError("incomplete baseline, device mismatch, or external GPU activity")

    return runtime


def verify_requests(r, data):
    requests, summary = r["rows"], r["summary"]
    if sorted(x["id"] for x in requests) != list(range(r["size"])) or len(requests) != summary["offered"]:
        raise ValueError("missing or duplicate request")
    done = [x for x in requests if x["outcome"] == "done" and x["status"] == 200]
    rejected = [x for x in requests if x["outcome"] == "rejected" and x["status"] == 429]
    if len(done) + len(rejected) != len(requests) or not done:
        raise ValueError("unexpected HTTP status or unterminated stream")
    for x in done:
        if not (0 <= x["ttft_ms"] <= x["elapsed_ms"] and 0 < x["tokens"] <= data["max_tokens"]
                and x["reason"] in ("length", "eos")):
            raise ValueError("invalid successful stream")
    for x in rejected:
        if x["tokens"] or x["ttft_ms"] is not None or x["elapsed_ms"] < 0:
            raise ValueError("invalid rejected response")
    expected_counts = dict(accepted_http_200=len(done), completed=len(done), rejected_429=len(rejected),
                           rejected_fraction=len(rejected)/len(requests), errors=0)
    if any(v != summary[k] for k, v in expected_counts.items()):
        raise ValueError("summary counters differ from request records")
    if bool(rejected) != (r["size"] == data["above"]):
        raise ValueError("burst did not exhibit expected admission behavior")
    for subset, column, group in [
        (done, "ttft_ms", "completed_ttft_ms"),
        (done, "elapsed_ms", "completed_e2e_ms"),
        (rejected, "elapsed_ms", "rejected_elapsed_ms"),
    ]:
        values = sorted(x[column] for x in subset)
        for p in (50, 95, 99):
            value = values[math.ceil(len(values)*p/100)-1] if values else None
            if value != summary[group][f"p{p}"]:
                raise ValueError(f"wrong {group} p{p}")


def verify_recovery(r):
    before, drained, after = (r[k] for k in ("before", "drained", "after"))
    free_at_start = [v["free"] for v in before["replicas"]]
    for state in (before, drained, after):
        if not state["healthy"] or state["active"] or any(
            v["waiting"] or v["running"] or v["pinned"] for v in state["replicas"]
        ):
            raise ValueError("service unhealthy or requests still active")
        if [v["free"] for v in state["replicas"]] != free_at_start:
            raise ValueError("KV page counts differ after recovery")
    if (r["summary"]["completed"] != drained["completed"] - before["completed"] or
            after["completed"] != drained["completed"] + 1 or after["cancelled"] != before["cancelled"] or
            r["followup"]["outcome"] != "done" or not r["recovered"]):
        raise ValueError("post-burst recovery counters differ")


def check(directory):
    data = json.loads(read(directory, "http.json"))
    runtime = monitored_samples(directory)
    rows = []
    expected = [(i+1, size) for i in range(data["repeats"])
                for size in ((data["below"], data["above"]) if i % 2 == 0 else (data["above"], data["below"]))]
    if [(r["trial"], r["size"]) for r in data["rounds"]] != expected:
        raise ValueError("incomplete or reordered trial matrix")
    for r in [data["warmup"], *data["rounds"]]:
        verify_requests(r, data)
        verify_recovery(r)
        start = datetime.fromisoformat(r["start_utc"]).timestamp()
        end = start + (r["followup"]["start_ms"] + r["followup"]["elapsed_ms"])/1000
        if start < runtime[0]["start"] or end > runtime[-1]["end"]:
            raise ValueError("monitored interval does not cover HTTP round and follow-up")
        sampled = [x["state"] for x in r["samples"]]
        rows.append(dict(trial=r.get("trial", "warmup"), size=r["size"],
                         sampled_active_peak=max(s["active"] for s in sampled),
                         sampled_waiting_peak=max(sum(v["waiting"] for v in s["replicas"]) for s in sampled),
                         sampled_running_peak=max(sum(v["running"] for v in s["replicas"]) for s in sampled),
                         gpu_samples_in_window=sum(start <= g["start"] <= end for g in runtime),
                         **r["summary"]))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    for row in check(args.directory):
        print(json.dumps(row, ensure_ascii=False))
