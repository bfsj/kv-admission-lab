"""Offline verification of worker page provenance, matched histories and candidate scores."""

import argparse
import json
import math
from pathlib import Path


def rows(path):
    with path.open() as src:
        return [json.loads(l) for l in src]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--source-data",type=Path)
    args = parser.parse_args()
    samples = rows(args.archive/"gpu.jsonl")
    report = json.loads((args.archive/"monitor-result.json").read_text())
    assert report["device"] == 1 and report["ok"] and report["exit"] == 0
    assert len(samples)>15 and all(s["phase"]=="baseline" and not s["processes"] and
                                   int(s["card"]["utilization.gpu"])==0 for s in samples[:15])
    assert all(s["card"]["uuid"]==report["uuid"] and not s["external"] and
               all(p["ours"] and p["group"]==report["process_group"] for p in s["processes"]) for s in samples)
    records = rows(args.archive/"records.jsonl")
    assert len(records)==2
    if args.source_data:
        original = {}
        with (args.source_data/"cases.jsonl").open() as f:
            for line in f:
                source_case = json.loads(line)
                if source_case["trial"] != 1:
                    break
                original[tuple(source_case["arm"])] = source_case
        assert len(original) == 8
        trace = {r["id"]:r["prompt"] for r in rows(args.source_data/"trace.jsonl")}
    for r in records:
        c = r["selection"]
        assert samples[0]["start"] <= r["start"] <= r["end"] <= samples[-1]["end"]
        assert c["donor_prompt"][:256] == c["prompt"][:256] and c["decoy_prompt"][:256] != c["prompt"][:256]
        assert c["output_position"] == len(c["common_output"])+1 and c["off_token"]!=c["on_token"]
        if args.source_data:
            assert [trace[c[k]] for k in ("id","donor","decoy")] == [c["prompt"],c["donor_prompt"],c["decoy_prompt"]]
            for share, key in ((False,"off_token"),(True,"on_token")):
                arm = original[128,False,share]
                row = next(s for s in arm["rows"] if s["id"]==c["id"])
                assert row["tokens"][:c["output_position"]] == c["common_output"]+[c[key]]
                assert row["first_page_ids"] == (c["source_active_page_ids"] if share else [])
        off,on = r["arms"]
        assert off["share"] is False and on["share"] is True
        for arm in r["arms"]:
            assert arm["first"]["decoy_page"] != arm["first"]["donor_page"]
            assert len(arm["emitted"])==c["output_position"]
            assert all(s["q"] <= 128 for s in arm["steps"])
        assert off["first"]["worker_history"] == 0 and off["first"]["pages"] == []
        f = on["first"]
        assert f["worker_history"]==256 and f["pages"]==[f["donor_page"]]==[f["target_first_page"]]
        assert f["target_sha256"]==f["donor_sha256"] and len(f["donor_sha256"])==64
        for a,b in zip(off["emitted"],on["emitted"],strict=True):
            assert a["shape"]==b["shape"] and a["seen_tokens"]==b["seen_tokens"] and a["reference"]==b["reference"]
            for e in (a,b):
                assert e["seen_tokens"]==len(c["prompt"])+e["position"]-1
                assert e["versus_reference"]["max_abs"]>=0 and math.isfinite(e["versus_reference"]["cosine"])
                for rank in (e["candidate"],e["reference"]):
                    assert all(math.isfinite(x) for x in rank["top_scores"]+rank["observed_scores"])
                    assert all(abs(rank["top_scores"][0]-v-gap)<1e-5 for v,gap in zip(rank["observed_scores"],rank["gap_to_max"],strict=True))
        last_a,last_b=off["emitted"][-1],on["emitted"][-1]
        print(c["id"],c["output_position"],"original",c["off_token"],c["on_token"],"isolated",
              last_a["candidate"]["argmax"],last_b["candidate"]["argmax"],"gold",last_a["reference"]["argmax"],
              "original candidate gaps from full-recompute max",last_a["reference"]["gap_to_max"])
    print("verified",len(records),"tickets;",len(samples),"device samples")


if __name__ == "__main__":
    main()
