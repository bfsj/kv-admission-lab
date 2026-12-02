"""Reconcile archived HTTP observations against the SQLite event log and device samples."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def read_round(folder):
    obs = json.loads((folder / "observations.json").read_text(encoding="utf-8"))
    w, p, g = (obs[k] for k in ("worker_fault", "page_pressure", "gateway_restart"))
    expected = {w["killed"]: w["impacted"], w["peer"]: w["healthy"], w["followup"]: w["follow"],
                p["held"]: p["holder_journal"]["events"], p["waiting"]: p["waiter"], g["request"]: g["full"]["events"]}
    expected.update(zip(g["new_requests"], g["completions"], strict=True))
    assert len(expected) == 8 and len(set(expected)) == 8
    conn = sqlite3.connect((folder / "events.sqlite").resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        requests = conn.execute("SELECT id,status,last_event FROM requests ORDER BY id").fetchall()
        states = Counter(status for _, status, _ in requests)
        assert states == {"done": 5, "error": 2, "cancelled": 1}
        assert set(expected) == {rid for rid, _, _ in requests}
        for rid, status, last in requests:
            rows = conn.execute("SELECT seq,kind,payload FROM events WHERE request_id=? ORDER BY seq", (rid,))
            frames = [dict(id=seq, event=kind, data=json.loads(data)) for seq, kind, data in rows]
            assert frames == expected[rid] and [f["id"] for f in frames] == list(range(1, last + 1))
            assert frames[-1]["event"] == status and all(f["event"] == "token" for f in frames[:-1])
            if status == "done":
                assert frames[-1]["data"]["generated"] == len(frames) - 1
    finally:
        conn.close()
    assert w["impacted"][-1]["event"] == "error"
    assert w["healthy"][-1]["event"] == w["follow"][-1]["event"] == "done"
    assert len(g["received"]) == 3 and all(f["event"] == "token" for f in g["received"])
    assert g["received"] + g["after_cursor"]["events"] == g["full"]["events"]
    assert g["full"]["events"][-1]["data"] == {"message":"gateway restarted"}
    assert p["oversized"] == 400 and 768 < obs["before"]["long_input"] <= 896
    metrics = {row["label"]: row for row in obs["checkpoints"]}
    assert metrics["one_failed"]["healthy"] and [r["healthy"] for r in metrics["one_failed"]["replicas"]] == [False, True]
    assert metrics["pool_full_waiter"]["replicas"][1]["pinned"] == 4
    assert metrics["pool_full_waiter"]["replicas"][1]["free"] == 0
    assert metrics["pool_full_waiter"]["replicas"][1]["waiting"] >= 1
    assert metrics["pool_reclaimed"]["cancelled"] == 1 and metrics["pool_reclaimed"]["active"] == 0
    assert all(r["pinned"] == 0 and r["free"] == 4 for r in metrics["pool_reclaimed"]["replicas"])
    assert metrics["restart_routes"]["active"] == 0
    assert all(r["completed"] == 1 and r["healthy"] and r["free"] == 4 for r in metrics["restart_routes"]["replicas"])
    times = obs["injection_unix"]
    assert times["worker_kill"] <= times["worker_error_received"] <= times["cancel_inflight"]
    assert times["cancel_inflight"] < times["gateway_kill"] < times["restarted_healthy"] <= metrics["restart_routes"]["unix"]
    return dict(trial=int(folder.name.split("-")[-1]), records=len(expected), states=dict(states),
                confirmed=len(g["received"]), replayed_after_cursor=len(g["after_cursor"]["events"]),
                worker_error_ms=obs["failed_stream_terminal_ms"], restart_ms=obs["restart_ms"],
                full_recovery_ms=(times["restarted_healthy"]-times["gateway_kill"])*1000,
                pages_released=[r["free"] for r in metrics["pool_reclaimed"]["replicas"]],
                pool_waiters=metrics["pool_full_waiter"]["replicas"][1]["waiting"],
                new_requests=g["new_requests"], window=[times["worker_kill"],metrics["restart_routes"]["unix"]],
                workers_before=obs["before"]["workers"], workers_after=obs["after"]["workers"])


def check(root, monitor=None):
    env = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    rounds = [read_round(root / f"round-{n}") for n in range(1, env["rounds"] + 1)]
    report = dict(model=env["model"], rounds=rounds)
    if monitor:
        samples = [json.loads(s) for s in (monitor / "gpu.jsonl").read_text().splitlines()]
        assert (monitor / "OK").is_file() and len(samples) > 15
        devices = {}
        for i, s in enumerate(samples):
            target = {c["uuid"]:c for c in s["cards"] if c["index"] in ("0", "1")}
            assert len(target) == 2 and not s["external"]
            devices = {c["index"]:c["uuid"] for c in target.values()}
            if i < 15:
                assert s["phase"] == "baseline" and s["idle"]
                assert all(int(c["utilization.gpu"]) == 0 for c in target.values())
                assert not any(a["gpu_uuid"] in target for a in s["compute"])
            else:
                assert s["phase"] == "run"
                assert all(a["ours"] is True for a in s["compute"] if a["gpu_uuid"] in target)
        assert [devices["0"],devices["1"]] == env["cuda_mask"].split(",")
        for r in rounds:
            start, end = r["window"]
            assert samples[0]["start"] < start < end < samples[-1]["end"]
            r["samples_in_window"] = sum(start <= s["start"] <= end for s in samples)
            assert r["samples_in_window"] > 0
            for ordered_workers in (r["workers_before"], r["workers_after"]):
                for lane, pid in enumerate(ordered_workers):
                    assert any(a["gpu_uuid"] == devices[str(lane)] and int(a["pid"]) == pid and a["ours"]
                               for s in samples for a in s["compute"])
        report["monitor"] = dict(samples=len(samples), baseline=15, devices=devices,
                                 max_interval_s=max(b["start"]-a["start"] for a,b in zip(samples,samples[1:])))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--monitor", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.monitor), indent=2))
