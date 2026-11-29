"""Check the fixed-history GPU diagnostic using only its saved rows and device log."""

import json
import math
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent / "logits-window"
    cases = [json.loads(line) for line in (root/"logits.jsonl").read_text().splitlines()]
    samples = [json.loads(line) for line in (root/"gpu.jsonl").read_text().splitlines()]
    manifest = json.loads((root/"monitor-result.json").read_text())
    assert manifest["ok"] and manifest["exit"] == 0 and len(samples) > 15
    assert all(s["phase"] == "baseline" and int(s["card"]["utilization.gpu"]) == 0 and
               not s["processes"] for s in samples[:15])
    assert all(s["card"]["uuid"] == manifest["uuid"] and not s["external"] and
               all(p["ours"] and p["group"] == manifest["process_group"] for p in s["processes"])
               for s in samples)
    assert len(cases) == 4 and {(c["guarded"],c["mixed"]) for c in cases} == {
        (g,m) for g in (False,True) for m in (False,True)}
    gold, summary = None, []
    for c in cases:
        rows = c["comparisons"]
        indices = {(r["id"],r["output_step"]):r["expected"] for r in rows}
        assert len(rows) == 41 and set(indices) == {
            (rid, i+1) for rid, n in enumerate((1,16,16,4,4)) for i in range(n)}
        assert gold is None or gold == indices
        gold = indices
        assert samples[0]["start"] < c["start"] <= c["end"] < samples[-1]["end"]
        for step in c["steps"]:
            assert 0 < sum(step["scheduled"]) <= 128
        hit = next(s for s in c["steps"] if 3 in s["rids"])
        assert hit["cached"][hit["rids"].index(3)] == 256
        assert all(math.isfinite(r["cosine"]) and -1.00001 <= r["cosine"] <= 1.00001 for r in rows)
        differences = [r for r in rows if r["expected"] != r["predicted"]]
        summary.append(dict(guarded=c["guarded"], mixed=c["mixed"], emitted=len(rows),
                            exact=len(rows)-len(differences), min_cosine=min(r["cosine"] for r in rows),
                            mixed_positions=sum(r["mixed_batch"] for r in rows), first_cached_tokens=256,
                            differences=differences))
    out = dict(arms=summary, samples=len(samples), baseline=15, uuid=manifest["uuid"],
               max_sampling_interval_s=max(b["start"]-a["start"] for a,b in zip(samples,samples[1:])))
    (root/"summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    for r in summary:
        print(r["guarded"], r["mixed"], f"{r['exact']}/{r['emitted']}", round(r["min_cosine"],6))


if __name__ == "__main__":
    main()
