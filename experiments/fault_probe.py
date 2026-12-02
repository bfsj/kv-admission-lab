"""Run worker death, full KV pool, cancellation and gateway crash over real HTTP."""

import argparse
import asyncio
from contextlib import suppress
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic, time

import aiohttp


REPO = Path(__file__).resolve().parents[1]


class Gateway:
    def __init__(self, root, port, epoch, model):
        self.ready = root / f"ready-{epoch}.json"
        self.log = (root / f"gateway-{epoch}.log").open("x")
        cmd = [sys.executable, "-B", "-m", "experiments.fault_lab_gateway", "--root", str(root),
               "--ready", str(self.ready), "--port", str(port)]
        if model:
            cmd.extend(["--model", model])
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)

    async def wait_ready(self, client, url):
        start = monotonic()
        while monotonic() - start < 180:
            if self.proc.poll() is not None:
                raise RuntimeError(f"gateway exit {self.proc.returncode}: {self.log.name}")
            if self.ready.exists():
                with suppress(aiohttp.ClientConnectionError):
                    async with client.get(url + "/metrics") as r:
                        if r.status == 200 and (await r.json())["healthy"]:
                            self.meta = json.loads(self.ready.read_text())
                            assert self.meta["pid"] == self.proc.pid
                            return (monotonic() - start) * 1000
            await asyncio.sleep(.03)
        raise TimeoutError("gateway readiness timeout")

    def kill_first_worker(self):
        self.proc.send_signal(signal.SIGUSR1)

    async def stop(self, abrupt=False):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGKILL if abrupt else signal.SIGINT)
        try:
            await asyncio.to_thread(self.proc.wait, 15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            await asyncio.to_thread(self.proc.wait, 5)
        self.log.close()


class Probe:
    def __init__(self, client, url):
        self.client, self.url = client, url
        self.checkpoints = []

    async def post(self, prompt="hello", tokens=12):
        resp = await self.client.post(self.url + "/generate", json={"prompt": prompt, "max_tokens": tokens})
        assert resp.status == 200, (resp.status, await resp.text())
        return resp, int(resp.headers["X-Request-ID"])

    async def snapshot(self, rid, after=0):
        async with self.client.get(f"{self.url}/requests/{rid}/events?after={after}") as resp:
            assert resp.status == 200
            return await resp.json()

    async def metrics(self, name, condition=lambda _: True):
        until = monotonic() + 12
        while monotonic() < until:
            async with self.client.get(self.url + "/metrics") as r:
                state = await r.json()
            if condition(state):
                self.checkpoints.append(dict(label=name, unix=time(), **state))
                return state
            await asyncio.sleep(.01)
        raise TimeoutError(f"{name}: last state {state}")


async def next_frame(resp):
    fields = {}
    while True:
        line = await asyncio.wait_for(resp.content.readline(), timeout=20)
        if not line:
            raise EOFError("response ended before an SSE event")
        if not line.strip():
            return dict(id=int(fields["id"]), event=fields["event"], data=json.loads(fields["data"]))
        key, value = line.decode().rstrip("\r\n").split(": ", 1)
        fields[key] = value


async def finish(resp, prior=()):
    frames = list(prior)
    while not frames or frames[-1]["event"] == "token":
        frames.append(await next_frame(resp))
    resp.release()
    assert [f["id"] for f in frames] == list(range(1, len(frames) + 1))
    return frames


async def trial(root, model):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    gateway = Gateway(root, port, 1, model)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as client:
            p = Probe(client, url)
            first_boot_ms = await gateway.wait_ready(client, url)
            before = gateway.meta
            assert 768 < before["long_input"] <= 896
            dead, a = await p.post(tokens=128)
            live, b = await p.post(tokens=12)
            t1, t2 = await asyncio.gather(next_frame(dead), next_frame(live))
            assert t1["event"] == t2["event"] == "token"
            kill_unix, kill_start = time(), monotonic()
            gateway.kill_first_worker()
            impacted = await finish(dead, [t1])
            failure_ms = (monotonic() - kill_start) * 1000
            failure_detected_unix = time()
            healthy = await finish(live, [t2])
            assert impacted[-1]["event"] == "error" and healthy[-1]["event"] == "done"
            assert (await p.snapshot(a))["events"] == impacted
            await p.metrics("one_failed", lambda s: s["active"] == 0 and s["healthy"]
                            and [i["healthy"] for i in s["replicas"]] == [False, True])
            next_req, c = await p.post(tokens=4)
            next_ok = await finish(next_req)
            assert next_ok[-1]["event"] == "done"

            # Four physical pages are held by a single long prompt on the surviving replica.
            holder, d = await p.post(("hello " * 780).strip(), 128)
            first = await next_frame(holder)
            waiter, e = await p.post(tokens=5)
            await p.metrics("pool_full_waiter", lambda s: s["replicas"][1]["free"] == 0
                            and s["replicas"][1]["waiting"] >= 1 and s["active"] == 2)
            cancelled_unix = time()
            holder.close()
            served = await finish(waiter)
            assert served[-1]["event"] == "done"
            await p.metrics("pool_reclaimed", lambda s: s["cancelled"] == 1 and not s["active"]
                            and all(i["free"] == 4 and not i["pinned"] for i in s["replicas"]))
            cancelled = await p.snapshot(d)
            assert cancelled["status"] == "cancelled" and cancelled["events"][0] == first
            async with client.post(url + "/generate", json={"prompt":"hello " * 1000, "max_tokens":128}) as response:
                oversized = response.status
                assert oversized == 400
            recovering, f = await p.post(tokens=192)
            received = [await next_frame(recovering) for _ in range(3)]
            assert all(frame["event"] == "token" for frame in received)
            gateway_kill_unix = time()
            await gateway.stop(abrupt=True)
            recovering.close()
            restart_start = monotonic()
            gateway = Gateway(root, port, 2, model)
            await gateway.wait_ready(client, url)
            restart_ms = (monotonic() - restart_start) * 1000
            restart_ready_unix = time()
            full = await p.snapshot(f)
            tail = await p.snapshot(f, received[-1]["id"])
            assert full["events"] == received + tail["events"]
            assert full["events"][-1]["data"] == {"message":"gateway restarted"}
            assert [x["id"] for x in full["events"]] == list(range(1, full["last_event"] + 1))
            assert (await p.snapshot(a))["events"] == impacted
            x, y = await asyncio.gather(p.post(tokens=6), p.post(tokens=6))
            finished = await asyncio.gather(finish(x[0]), finish(y[0]))
            assert all(frames[-1]["event"] == "done" for frames in finished)
            assert min(x[1], y[1]) > f
            await p.metrics("restart_routes", lambda s: not s["active"] and
                            all(i["healthy"] and i["completed"] == 1 and i["free"] == 4 for i in s["replicas"]))
            return dict(before=before, after=gateway.meta, first_boot_ms=first_boot_ms, restart_ms=restart_ms,
                        injection_unix=dict(worker_kill=kill_unix, worker_error_received=failure_detected_unix,
                                            cancel_inflight=cancelled_unix, gateway_kill=gateway_kill_unix,
                                            restarted_healthy=restart_ready_unix),
                        failed_stream_terminal_ms=failure_ms, checkpoints=p.checkpoints,
                        worker_fault=dict(killed=a, peer=b, followup=c, impacted=impacted, healthy=healthy, follow=next_ok),
                        page_pressure=dict(held=d, waiting=e, holder_journal=cancelled, waiter=served, oversized=oversized),
                        gateway_restart=dict(request=f, received=received, full=full, after_cursor=tail,
                                             new_requests=[x[1],y[1]], completions=finished))
    finally:
        await gateway.stop()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--model", help="Use two available CUDA devices with the supplied local Qwen weights")
    args = parser.parse_args()
    if sys.platform != "linux" or args.rounds < 1:
        parser.error("Linux signals and at least one round required")
    if not args.model:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.out.mkdir(parents=True, exist_ok=False)
    files = ["engine/stream_api.py", "engine/cache_policy.py", "engine/event_journal.py",
             "experiments/fault_lab_gateway.py", "experiments/fault_probe.py",
             "experiments/replica_bench.py", "engine/nano_worker.py", "engine/chunked_prefill.py"]
    meta = dict(argv=sys.argv, python=sys.version, host=os.uname().nodename, unix_start=time(),
                model=args.model, cuda_mask=os.environ.get("CUDA_VISIBLE_DEVICES"), rounds=args.rounds,
                packages={k:version(k) for k in ["aiohttp","torch","transformers","tokenizers"]},
                source_sha256={Path(s).name:hashlib.sha256((REPO/s).read_bytes()).hexdigest() for s in files})
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2))
    for n in range(1, args.rounds + 1):
        folder = args.out / f"round-{n}"
        folder.mkdir()
        result = await trial(folder, args.model)
        (folder / "observations.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"round {n}: worker isolation, saturated pool, cursor replay and restart passed", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
