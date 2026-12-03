"""Recompute the published GPU studies in a disposable checkout copy (stdlib only)."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def run(root, *args):
    env = {**os.environ, "PYTHONUTF8": "1"}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    result = subprocess.run([sys.executable, "-B", *args], cwd=root, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    label = " ".join(args)
    if result.returncode:
        sys.stderr.buffer.write(result.stdout)
        raise SystemExit(f"FAILED {label} (exit {result.returncode})")
    print(f"OK  {label}", flush=True)


def check_fingerprints(cache):
    for line in (cache / "remote-sha256.txt").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Recorded input changed: {name}")
    sources = json.loads((cache / "reproduction.json").read_text())["source_sha256"]
    with ZipFile(cache / "measured-sources.zip") as archive:
        for name, expected in sources.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Recorded source changed: {name}")
    print(f"OK  cache run files and {len(sources)} measured source fingerprints", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="kv-release-") as tmp:
        root = Path(tmp) / "repo"
        shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", "rerun"))
        check_fingerprints(root / "results/cache-v2")
        run(root, "-m", "checks.check_cache_factorial", "results/cache-v2/data")
        run(root, "results/cache-v2/diagnostic/check.py", "results/cache-v2/diagnostic",
            "--source-data", "results/cache-v2/data")
        run(root, "-m", "checks.check_mixed_study", "results/mixed-4b-20261129/data")
        run(root, "results/mixed-4b-20261129/verify_logits.py")
        for batch in ("baseline", "paired"):
            run(root, "-m", "checks.nine_streams_summary", f"results/nine-streams-4b-20261129/{batch}/cases.jsonl.gz")
        run(root, "-m", "checks.pd_check", "results/pd-v2")
        run(root, "-m", "checks.check_fault_study", "results/fault-v2/cpu")
        run(root, "-m", "checks.check_fault_study", "results/fault-v2/gpu/data", "--monitor", "results/fault-v2/gpu")
        run(root, "-m", "checks.check_stream_load", "results/http-burst-4b")
        router = Path(tmp) / "router"
        with ZipFile(root / "results/router-gpu-replay.zip") as archive:
            archive.extractall(router)
        run(router, "analyze.py", "completed-03")
        run(root, "-m", "checks.check_routing_probe")
        run(root, "-m", "checks.check_cache_repeat")
        run(root, "-m", "checks.check_output_consistency")


if __name__ == "__main__":
    main()
