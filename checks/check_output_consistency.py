"""Offline audit of paired free generation and same-history GPU logit probes."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import struct


ARMS = ("original", "mixed", "reference")
PAIRS = list(combinations(ARMS, 2))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def digest_tokens(tokens):
    return sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def load_base(data):
    trace = rows(data / "trace.jsonl")
    ref = {
        r["id"]: [s["token"] for s in r["steps"]]
        for r in rows(data / "reference.jsonl")
    }
    cases = {
        ("mixed" if c["arm"][1] else "original", c["trial"]): c
        for c in rows(data / "cases.jsonl")
        if c["arm"][0] == 128 and c["arm"][2]
    }
    if sorted(ref) != list(range(128)) or [r["id"] for r in trace] != sorted(ref):
        raise ValueError(
            "expected the archived 128-ticket trace and full-recompute reference"
        )
    answers = {
        name: {r["id"]: r["tokens"] for r in cases[name, 1]["rows"]}
        for name in ARMS[:2]
    }
    answers["reference"] = ref
    return trace, cases, answers


def make_plan(trace, answers):
    events = []
    for left, right in PAIRS:
        for req in trace:
            rid = req["id"]
            a, b = answers[left][rid], answers[right][rid]
            mismatch = next(
                (i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None
            )
            if mismatch is None:
                continue
            prefix = req["prompt"] + a[:mismatch]
            events.append(
                dict(
                    pair=[left, right],
                    id=rid,
                    position=mismatch + 1,
                    candidates=[a[mismatch], b[mismatch]],
                    history_sha256=digest_tokens(prefix),
                    history_len=len(prefix),
                )
            )
    return events


def paired_repeats(cases):
    out = []
    for a, b in [("original", "original"), ("mixed", "mixed"), ("original", "mixed")]:
        ta = sorted(t for name, t in cases if name == a)
        tb = sorted(t for name, t in cases if name == b)
        pairs = combinations(ta, 2) if a == b else product(ta, tb)
        for i, j in pairs:
            left, right = cases[a, i]["rows"], cases[b, j]["rows"]
            if (
                len(left) != 128
                or len(right) != 128
                or any(r["id"] != s["id"] for r, s in zip(left, right, strict=True))
            ):
                raise ValueError("unpaired requests")
            out.append(
                dict(
                    a=a,
                    trial_a=i,
                    b=b,
                    trial_b=j,
                    exact=sum(
                        r["tokens"] == s["tokens"]
                        for r, s in zip(left, right, strict=True)
                    ),
                )
            )
    return out


def gap_band(value):
    if value == 0:
        return "tie"
    if value <= 1:
        return "(0,1] ULP"
    if value <= 2:
        return "(1,2] ULP"
    return ">2 ULP"


def audit(data, result):
    recorded = set()
    for line in (result / "remote-sha256.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert (
            name not in recorded
            and Path(name).name == name
            and sha256((result / name).read_bytes()).hexdigest() == digest
        )
        recorded.add(name)
    assert {"probe.jsonl", "gpu.jsonl", "monitor-result.json", "run.log"} <= recorded
    trace, cases, answers = load_base(data)
    records = {r["arm"]: r for r in rows(result / "probe.jsonl")}
    gpu = rows(result / "gpu.jsonl")
    watch = json.loads((result / "monitor-result.json").read_text())
    baseline = [g for g in gpu if g["phase"] == "baseline"]
    assert watch["ok"] and watch["exit"] == 0 and len(baseline) == 15
    assert all(
        int(g["card"]["utilization.gpu"]) == 0 and not g["processes"] for g in baseline
    )
    assert all(g["card"]["uuid"] == watch["uuid"] and not g["external"] for g in gpu)
    assert all(
        p["ours"] and p["group"] == watch["process_group"]
        for g in gpu
        for p in g["processes"]
    )
    ref = {r["id"]: r["steps"] for r in rows(data / "reference.jsonl")}
    plan = make_plan(trace, answers)
    maps = {}
    for arm in ARMS[:2]:
        rec = records[arm]
        case = cases[arm, 1]
        assert len(rec["layout"]) == rec["steps"] == case["steps"]
        assert [s["step"] for s in rec["layout"]] == list(range(case["steps"]))
        assert rec["checked_writes"] == sum(sum(s["q"]) for s in rec["layout"])
        assert rec["checked_cached_positions"] == sum(
            sum(s["k"]) - sum(s["q"]) for s in rec["layout"]
        )
        assert rec["preemptions"] == case["preemptions"]
        assert (
            rec["uuid"] == watch["uuid"]
            and watch["start"] <= rec["start"] < rec["end"] <= watch["end"]
        )
        assert (
            rec["trace_sha256"]
            == sha256((data / "trace.jsonl").read_bytes()).hexdigest()
        )
        assert rec["checked_outputs"] == sum(len(r["tokens"]) for r in case["rows"])
        assert any(
            rec["start"] < g["start"] < rec["end"] and g["processes"] for g in gpu
        )
        expected_pages = [
            (r["id"], r["step"], p)
            for r in case["worker_page_checks"]
            for p in r["physical_pages"]
        ]
        assert [
            (r["id"], r["step"], r["physical"]) for r in rec["reused_pages"]
        ] == expected_pages
        obs = {
            (r["id"], r["position"], r["history_sha256"]): r
            for r in rec["observations"]
        }
        assert len(obs) == len(rec["observations"])
        maps[arm] = obs
        for key, o in obs.items():
            rid, pos, h = key
            assert (
                digest_tokens(trace[rid]["prompt"] + answers[arm][rid][: pos - 1]) == h
            )
            assert o["joint"]["token"] == answers[arm][rid][pos - 1]
            step = rec["layout"][o["step"]]
            assert step["rids"][o["row"]] == rid and step["rids"] == o["shape"]["rids"]
            assert step["q"] == o["shape"]["q"] and step["k"] == o["shape"]["k"]
            if answers[arm][rid][: pos - 1] == answers["reference"][rid][: pos - 1]:
                archived = ref[rid][pos - 1]
                assert (
                    o["full"]["token"],
                    o["full"]["top_ids"],
                    o["full"]["top_scores"],
                ) == (archived["token"], archived["ids"], archived["logits"])
    summary = []
    for ev in plan:
        rid, pos, tokens = ev["id"], ev["position"], ev["candidates"]
        key = (rid, pos, ev["history_sha256"])
        a, b = ev["pair"]
        oa = maps[a][key]
        full = oa["full"]
        ob = maps[b][key] if b != "reference" else None
        if ob is not None:
            assert ob["full"] == full
        result_row = dict(
            pair=f"{a}/{b}",
            id=rid,
            first_token=pos,
            history_length=ev["history_len"],
            history_sha256=ev["history_sha256"],
            token_A=tokens[0],
            token_B=tokens[1],
            reference_history=answers[a][rid][: pos - 1]
            == answers["reference"][rid][: pos - 1],
        )
        paths = {"A": oa["joint"], "B": ob["joint"] if ob else full, "full": full}
        assert paths["A"]["token"] == tokens[0] and paths["B"]["token"] == tokens[1]
        for name, path in paths.items():
            result_row.update(
                {
                    f"{name}_argmax": path["token"],
                    f"{name}_top2_ids": "/".join(str(t) for t in path["top_ids"][:2]),
                    f"{name}_top2_scores": "/".join(
                        str(t) for t in path["top_scores"][:2]
                    ),
                    f"{name}_top12_gap": path["top12_gap"],
                }
            )
            for label, token in zip(("A", "B"), tokens, strict=True):
                for field, value in path["candidates"][str(token)].items():
                    result_row[f"{name}_{label}_{field}"] = value
        best = full["top_scores"][0]
        worse_gap = max(best - full["candidates"][str(t)]["score"] for t in tokens)
        result_row.update(
            full_worse_gap=worse_gap,
            full_ulp=full["ulp"],
            full_worse_gap_ulp=worse_gap / full["ulp"],
            full_band=gap_band(worse_gap / full["ulp"]),
        )
        for name, o in [("A", oa), ("B", ob)]:
            result_row[f"{name}_step"] = o["step"] if o else ""
            result_row[f"{name}_path"] = o["shape"]["path"] if o else "full"
            result_row[f"{name}_batch"] = len(o["shape"]["rids"]) if o else 1
            result_row[f"{name}_solo_argmax"] = o["solo"]["token"] if o else ""
            result_row[f"{name}_same_batch_max_abs"] = o["repeat_max_abs"] if o else ""
            result_row[f"{name}_solo_max_abs"] = o["solo_max_abs"] if o else ""
        summary.append(result_row)
    return paired_repeats(cases), summary


def crossover_rows(root, comparisons):
    def observations(folder):
        return {
            r["arm"]: {
                (x["id"], x["position"], x["history_sha256"]): x
                for x in r["observations"]
            }
            for r in rows(folder / "probe.jsonl")
        }

    first = observations(root)
    cross = observations(root / "crossover")
    relocation = observations(root / "relocation")
    out = []
    for r in comparisons:
        if r["pair"] != "original/mixed":
            continue
        key = r["id"], r["first_token"], r["history_sha256"]
        row = dict(
            id=key[0],
            position=key[1],
            history_sha256=key[2],
            token_A=r["token_A"],
            token_B=r["token_B"],
        )
        common = {}
        for arm in ARMS[:2]:
            obs = cross[arm][key]
            relocated = relocation[arm][key]
            assert {k: v for k, v in obs.items() if k != "crossover"} == first[arm][key]
            assert {k: v for k, v in relocated.items() if k != "crossover"} == first[
                arm
            ][key]
            q = obs["shape"]["q"][obs["row"]]
            k = obs["shape"]["k"][obs["row"]]
            valid = q == 1 and k > 1
            assert ("crossover" in obs) == valid
            row[f"{arm}_native_q"] = q
            assert ("crossover" in relocated) == valid
            if valid:
                both = relocated["crossover"]
                assert {k: both[k] for k in ("resident", "full_past")} == obs[
                    "crossover"
                ]
                assert both["resident_copy"] == both["resident"]
                info = both["previous_kv"]
                assert len(info["table"]) == (k + 255) // 256
                if "rebuilt_sha256" in common:
                    assert (
                        common["rebuilt_sha256"] == info["rebuilt_sha256"]
                        and common["table"] == info["table"]
                    )
                common.update(
                    rebuilt_sha256=info["rebuilt_sha256"], table=info["table"]
                )
            for name in (
                "count",
                "changed",
                "max_abs",
                "resident_sha256",
                "rebuilt_sha256",
            ):
                row[f"{arm}_previous_kv_{name}"] = (
                    relocated["crossover"]["previous_kv"][name] if valid else ""
                )
            for provenance in ["resident", "full_past", "resident_copy"]:
                native = obs["shape"]["path"]
                if valid and provenance == "resident":
                    assert obs["crossover"][provenance][native] == obs["solo"]
                for path in ["decode", "varlen"]:
                    s = relocated["crossover"][provenance][path] if valid else None
                    if provenance == "full_past" and valid:
                        if path in common:
                            assert common[path] == s
                        common[path] = s
                    prefix = f"{arm}_{provenance}_{path}"
                    row[f"{prefix}_argmax"] = s["token"] if s else ""
                    for label in ["A", "B"]:
                        row[f"{prefix}_score{label}"] = (
                            s["candidates"][str(row[f"token_{label}"])]["score"]
                            if s
                            else ""
                        )
        out.append(row)
    return out


def csv_bytes(items):
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return stream.getvalue().encode()


def unique_requests(comparisons):
    by_pair = {(r["id"], r["pair"]): r for r in comparisons}
    table = []
    for rid in sorted({r["id"] for r in comparisons}):
        row = {"id": rid}
        for a, b in PAIRS:
            key = f"{a}/{b}"
            r = by_pair.get((rid, key))
            for field in [
                "first_token",
                "full_worse_gap_ulp",
                "full_A_rank",
                "full_B_rank",
            ]:
                row[f"{key}_{field}"] = r[field] if r else ""
        table.append(row)
    return table


def main():
    if not __debug__:
        raise RuntimeError("run without -O so all data assertions are checked")
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parents[1]
    parser.add_argument("--data", type=Path, default=here / "results/cache-v2/data")
    parser.add_argument(
        "--repeat-data", type=Path, default=here / "results/cache-v2-repeat/data"
    )
    parser.add_argument(
        "--result", type=Path, default=here / "results/output-consistency"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write CSV; otherwise verify archived tables exactly",
    )
    args = parser.parse_args()
    repeats, summary = audit(args.data, args.result)
    trace, cases, _ = load_base(args.data)
    assert rows(args.repeat_data / "trace.jsonl") == trace
    for case in rows(args.repeat_data / "cases.jsonl"):
        budget, mixed, shared = case["arm"]
        if budget == 128 and shared:
            key = ("mixed" if mixed else "original", case["trial"])
            assert key not in cases
            cases[key] = case
    assert set(cases) == set(product(ARMS[:2], range(1, 9)))
    repeats = paired_repeats(cases)
    _, repeated_summary = audit(args.data, args.result / "crossover")
    assert summary == repeated_summary
    _, relocated_summary = audit(args.data, args.result / "relocation")
    assert summary == relocated_summary
    crossover = crossover_rows(args.result, summary)
    for name, entries in [
        ("paired-repeats.csv", repeats),
        ("first-divergences.csv", summary),
        ("unique-requests.csv", unique_requests(summary)),
        ("single-row-crossover.csv", crossover),
    ]:
        path = args.result / name
        content = csv_bytes(entries)
        if args.write:
            path.write_bytes(content)
        elif path.read_bytes().replace(b"\r\n", b"\n") != content:
            raise ValueError(f"archived {path.name} differs from raw results")
    for a, b in PAIRS:
        by = [r for r in summary if r["pair"] == f"{a}/{b}"]
        print(
            a,
            b,
            "first differences",
            len(by),
            "full margin in BF16 units",
            dict(Counter(r["full_band"] for r in by)),
        )
    print(
        "unique requests",
        len({r["id"] for r in summary}),
        "pair comparisons",
        len(repeats),
    )


if __name__ == "__main__":
    main()
