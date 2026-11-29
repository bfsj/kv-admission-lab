"""Run factorial rounds 5–8 with the archived runner in a fresh device window."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="unpacked measured-sources.zip")
    parser.add_argument("--original", type=Path, required=True, help="original results/cache-v2 archive")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data"))
    return parser.parse_args()


def main():
    args = arguments()
    spec = json.loads((args.original / "reproduction.json").read_text(encoding="utf-8-sig"))
    baseline = json.loads((args.original / "data/environment.json").read_text())
    for name, expected in spec["source_sha256"].items():
        if sha256((args.source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"recorded source changed: {name}")
    if sha256((args.model / "config.json").read_bytes()).hexdigest() != spec["model_config_sha256"]:
        raise ValueError("model configuration differs")
    sys.path.insert(0, str(args.source.resolve()))
    import cache_factorial as base
    import nanovllm

    checkout = Path(nanovllm.__file__).resolve().parent
    upstream = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if upstream != spec["upstream_commit"]:
        raise ValueError("upstream revision differs")
    packages = {name: metadata.version(name) for name in baseline["packages"]}
    if packages != baseline["packages"]:
        raise ValueError(f"software versions differ: {packages}")
    tokenizer = base.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    trace = base.text_trace(tokenizer, 36, 128, 17)
    warmup = base.text_trace(tokenizer, 36, 8, 81)
    if base.fingerprint(trace) != baseline["trace_sha256"]:
        raise ValueError("tokenized request trace differs")
    configs = {budget: base.Config(str(args.model), max_num_batched_tokens=budget, max_model_len=1024,
                                    max_num_seqs=16, num_kvcache_blocks=16) for budget in (128, 512)}
    args.out.mkdir(exist_ok=False)
    env = dict(model=str(args.model), trace_sha256=base.fingerprint(trace), warm_sha256=base.fingerprint(warmup),
               packages=packages, python=sys.version, host=platform.node(), mask=os.environ["CUDA_VISIBLE_DEVICES"],
               source_sha256=spec["source_sha256"], upstream_commit=upstream,
               driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               model_config_sha256=spec["model_config_sha256"], rounds=[5, 6, 7, 8], budgets=[128, 512],
               pages=16, page_tokens=256, max_seqs=16, max_model_len=1024, rate=36, seed=17)
    (args.out / "environment.json").write_text(json.dumps(env, indent=2))
    with (args.out / "trace.jsonl").open("x") as output:
        for request in trace:
            base.record(output, asdict(request))
    with base.torch.inference_mode():
        runner = base.PageProbeRunner(configs[512], 0, 16)
        try:
            def run(arm, requests):
                budget, mixed, shared = arm
                scheduler = base.TrackingScheduler(configs[budget], False, budget if mixed else None,
                                                   prefix_cache=shared)
                return base.drive(runner, scheduler, requests)

            with (args.out / "warmup.jsonl").open("x") as output:
                for arm in base.ARMS:
                    base.record(output, dict(arm=arm, **run(arm, warmup)))
            with (args.out / "cases.jsonl").open("x") as output:
                for t in range(4, 8):
                    order = base.ARMS[2*(t//2):] + base.ARMS[:2*(t//2)]
                    for arm in order[::1 if t % 2 == 0 else -1]:
                        base.record(output, dict(trial=t+1, arm=arm, **run(arm, trace)))
                        print("tickets", t+1, arm, flush=True)
        finally:
            base.torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
