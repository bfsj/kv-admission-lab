"""Private loopback fault-study fixture. Starts its own worker processes."""

import argparse
import asyncio
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import signal
import sys
from time import sleep
from types import SimpleNamespace


def cpu_worker():
    for line in sys.stdin:
        count = int(line)
        sleep(0.04)
        print(json.dumps([2] * count), flush=True)


def close_child(proc):
    proc.stdin.close()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    proc.stdout.close()


def main():
    if sys.argv[1:] == ["--cpu-worker"]:
        cpu_worker()
        return
    from aiohttp import web
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from engine.event_journal import EventJournal
    from engine.stream_api import Config, Service, application, replicas, receive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", help="Use two real CUDA replicas instead of delayed CPU token workers")
    args = parser.parse_args()
    with ExitStack() as stack:
        journal = EventJournal(args.root / "events.sqlite")
        stack.callback(journal.close)
        if args.model:
            tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            cfg = Config(args.model, num_kvcache_blocks=4, max_model_len=1024,
                         max_num_batched_tokens=4096, max_num_seqs=16)
            cfg.eos = tok.eos_token_id
            conns, cards = stack.enter_context(replicas([0, 1], args.model, 4))
            pids = [c.worker_pid for c in conns]
            processes = {p.pid: p for p in multiprocessing.active_children()}
            victim = processes[pids[0]]
            def exchange(lane, batch, prefill):
                conns[lane].send((batch, prefill))
                if not conns[lane].poll(60):
                    raise TimeoutError("worker timeout")
                return receive(conns[lane], "tokens")
        else:
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
                parser.error("set CUDA_VISIBLE_DEVICES='' for the CPU study")
            cfg = SimpleNamespace(num_kvcache_blocks=4, kvcache_block_size=256, max_num_seqs=16,
                                  max_num_batched_tokens=4096, max_model_len=1024, eos=3)
            raw = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "answer": 2, "[EOS]": 3}, unk_token="[UNK]"))
            raw.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="[EOS]", unk_token="[UNK]")
            children = []
            for _ in range(2):
                proc = subprocess.Popen([sys.executable, "-B", "-m", "experiments.fault_lab_gateway", "--cpu-worker"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                stack.callback(close_child, proc)
                children.append(proc)
            pids, cards = [p.pid for p in children], []
            victim = children[0]
            def exchange(lane, batch, prefill):
                proc = children[lane]
                proc.stdin.write(f"{len(batch)}\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise EOFError("worker closed stdout")
                return json.loads(line)
        async def infer(lane, batch, prefill):
            return await asyncio.to_thread(exchange, lane, batch, prefill)
        service = Service(cfg, 2, infer, router="rr")
        # Only this private fixture accepts SIGUSR1. It can stop exactly its
        # own first worker via the already-owned child process handle.
        signal.signal(signal.SIGUSR1, lambda *_: victim.kill())
        meta = dict(pid=os.getpid(), workers=pids, cards=cards, port=args.port,
                    long_input=len(tok.encode(("hello " * 780).strip(), add_special_tokens=False)))
        ready_tmp = args.ready.with_suffix(".tmp")
        ready_tmp.write_text(json.dumps(meta))
        ready_tmp.replace(args.ready)
        web.run_app(application(service, tok, journal), host="127.0.0.1", port=args.port,
                    handler_cancellation=True, print=None)


if __name__ == "__main__":
    main()
