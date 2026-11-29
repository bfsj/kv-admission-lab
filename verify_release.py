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
        run(root, "check_cache_factorial.py", "results/cache-v2/data")
        run(root, "results/cache-v2/diagnostic/check.py", "results/cache-v2/diagnostic",
            "--source-data", "results/cache-v2/data")
        run(root, "check_mixed_study.py", "results/mixed-4b-20261129/data")
        run(root, "results/mixed-4b-20261129/verify_logits.py")
        for batch in ("baseline", "paired"):
            run(root, "nine_streams_summary.py", f"results/nine-streams-4b-20261129/{batch}/cases.jsonl.gz")
        run(root, "pd_check.py", "results/pd-v2")
        run(root, "check_fault_study.py", "results/fault-v2/cpu")
        run(root, "check_fault_study.py", "results/fault-v2/gpu/data", "--monitor", "results/fault-v2/gpu")
        run(root, "check_stream_load.py", "results/http-burst-4b")
        router = Path(tmp) / "router"
        with ZipFile(root / "results/router-gpu-replay.zip") as archive:
            archive.extractall(router)
        run(router, "analyze.py", "completed-03")
        run(root, "check_cache_repeat.py")
        run(root, "check_output_consistency.py")


if __name__ == "__main__":
    main()
