"""Measure real HTTP/SSE bursts against a dedicated stream_api instance."""

import argparse
import asyncio
import json
import math
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import aiohttp

from experiments.stream_probe import frames


PROMPT = "请逐项说明订单退款的审核流程、所需材料和处理时限，并给出示例。"


def quantiles(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(p * len(ordered) / 100) - 1] if ordered else None
            for p in (50, 95, 99)}


def summarize(rows):
    completed = [r for r in rows if r["outcome"] == "done"]
    rejected = [r for r in rows if r["status"] == 429]
    return {
        "offered": len(rows),
        "accepted_http_200": sum(r["status"] == 200 for r in rows),
        "completed": len(completed),
        "rejected_429": len(rejected),
        "rejected_fraction": len(rejected) / len(rows),
        "errors": sum(r["outcome"] == "error" for r in rows),
        "completed_ttft_ms": quantiles(r["ttft_ms"] for r in completed),
        "completed_e2e_ms": quantiles(r["elapsed_ms"] for r in completed),
        "rejected_elapsed_ms": quantiles(r["elapsed_ms"] for r in rejected),
    }


async def metrics(session, url):
    async with session.get(url + "/metrics") as r:
        r.raise_for_status()
        return await r.json()


def idle(state):
    return (state["healthy"] and state["active"] == 0 and
            all(r["waiting"] == r["running"] == r["pinned"] == 0 for r in state["replicas"]))


async def request(session, url, index, max_tokens, origin):
    started = perf_counter()
    row = dict(id=index, start_ms=(started-origin)*1000, status=None, tokens=0,
               ttft_ms=None, outcome="error")
    try:
        async with session.post(url + "/generate", json={"prompt": PROMPT, "max_tokens": max_tokens}) as r:
            row["status"] = r.status
            row["server_id"] = r.headers.get("X-Request-ID")
            if r.status != 200:
                row["message"] = await r.text()
                if r.status == 429:
                    row["outcome"] = "rejected"
            else:
                async for event, data in frames(r):
                    if event == "token":
                        if not row["tokens"]:
                            row["ttft_ms"] = (perf_counter()-started)*1000
                        row["tokens"] += 1
                    elif event == "done":
                        if not 0 < row["tokens"] <= max_tokens or row["tokens"] != data["generated"]:
                            raise ValueError("invalid token count")
                        row.update(outcome="done", reason=data["reason"])
                        break
                    else:
                        raise ValueError(f"unexpected SSE event: {event} {data}")
                else:
                    raise ValueError("stream ended before done")
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError, KeyError) as exc:
        row["message"] = f"{type(exc).__name__}: {exc}"
    row["elapsed_ms"] = (perf_counter()-started)*1000
    return row


async def burst(clients, observer, url, size, max_tokens, interval):
    # One warm connection per simultaneous arrival, including the batches above 100.
    # Preparing sockets in groups also keeps TCP listen-backlog effects outside TTFT.
    for offset in range(0, size, 32):
        await asyncio.gather(*(metrics(s, url) for s in clients[offset:min(offset+32, size)]))
    before = await metrics(observer, url)
    if not idle(before):
        raise ValueError("probe requires an idle dedicated service")
    samples = []
    utc = datetime.now(timezone.utc).isoformat()
    origin = perf_counter()
    stop = asyncio.Event()

    async def poll():
        while not stop.is_set():
            start_ms = (perf_counter()-origin)*1000
            state = await metrics(observer, url)
            samples.append(dict(start_ms=start_ms, end_ms=(perf_counter()-origin)*1000, state=state))
            try:
                await asyncio.wait_for(stop.wait(), interval)
            except asyncio.TimeoutError:
                pass

    monitor = asyncio.create_task(poll())
    try:
        rows = await asyncio.gather(*(request(s, url, i, max_tokens, origin)
                                      for i, s in enumerate(clients[:size])))
    finally:
        stop.set()
        await monitor
    drained = await metrics(observer, url)
    followup = await request(clients[0], url, size, max_tokens, origin)
    after = await metrics(observer, url)
    summary = summarize(rows)
    recovered = (idle(drained) and idle(after) and followup["outcome"] == "done" and
                 drained["completed"] - before["completed"] == summary["completed"] and
                 after["completed"] == drained["completed"] + 1 and
                 after["cancelled"] == before["cancelled"] and
                 [r["free"] for r in before["replicas"]] == [r["free"] for r in after["replicas"]])
    return dict(start_utc=utc, size=size, before=before, samples=samples, rows=rows,
                summary=summary, drained=drained, followup=followup, after=after, recovered=recovered)


async def run(url, below, above, repeats, max_tokens, interval):
    async with AsyncExitStack() as stack:
        sessions = []
        for _ in range(above+1):
            s = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=1, keepalive_timeout=180),
                                      timeout=aiohttp.ClientTimeout(total=180))
            sessions.append(await stack.enter_async_context(s))
        clients, observer = sessions[:-1], sessions[-1]
        warmup = await burst(clients, observer, url, below, max_tokens, interval)
        rounds = []
        for trial in range(repeats):
            for size in ((below, above) if trial % 2 == 0 else (above, below)):
                row = await burst(clients, observer, url, size, max_tokens, interval)
                row["trial"] = trial+1
                rounds.append(row)
        passed = all(r["recovered"] and not r["summary"]["errors"] and
                     r["summary"]["completed"] > 0 and
                     (r["summary"]["rejected_429"] > 0) == (r["size"] == above)
                     for r in [warmup, *rounds])
        return dict(prompt=PROMPT, max_tokens=max_tokens, below=below, above=above, repeats=repeats,
                    sample_interval_ms=interval*1000, quantiles="nearest rank", warmup=warmup,
                    rounds=rounds, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--below", type=int, default=64)
    parser.add_argument("--above", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--sample-ms", type=int, default=50)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not (0 < args.below < args.above and args.repeats > 0 and 0 < args.max_tokens <= 256 and
            args.sample_ms > 0) or args.output.exists():
        parser.error("invalid sizes, repeats, token budget, sample interval, or output already exists")
    report = asyncio.run(run(args.url.rstrip("/"), args.below, args.above, args.repeats,
                             args.max_tokens, args.sample_ms/1000))
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(report, fp, ensure_ascii=False, separators=(",", ":"))
    for r in report["rounds"]:
        print(r["trial"], r["size"], json.dumps(r["summary"]), "recovered", r["recovered"])
    raise SystemExit(0 if report["passed"] else 1)
