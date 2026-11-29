"""Start one isolated replay after 15 clean samples; watch all visible compute PIDs."""
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def query(kind, columns):
    s = subprocess.check_output(["nvidia-smi", f"--query-{kind}="+",".join(columns),
                                 "--format=csv,noheader,nounits"], text=True, timeout=8)
    return [dict(zip(columns, (v.strip() for v in row))) for row in csv.reader(s.splitlines()) if row]


def snapshot(child):
    start = time.time()
    cards = query("gpu", ["index","uuid","name","utilization.gpu","memory.used","memory.total"])
    indices = os.environ.get("REPLAY_GPUS","1,2").split(",")
    selected = {v["uuid"] for v in cards if v["index"] in indices}
    assert len(selected) == 2
    procs = query("compute-apps", ["gpu_uuid","pid","used_memory"])
    for p in procs:
        try:
            p["ours"] = child is not None and os.getpgid(int(p["pid"])) == child.pid
        except ProcessLookupError:
            p["ours"] = None
    external = any(p["gpu_uuid"] in selected and p["ours"] is not True for p in procs)
    idle = all(int(c["utilization.gpu"]) == 0 for c in cards if c["uuid"] in selected)
    return dict(start=start,end=time.time(),phase="baseline" if child is None else "run",
                cards=cards,compute=procs,external=external,idle=idle)


def main():
    child = None
    try:
        with Path("gpu.jsonl").open("x", buffering=1) as f:
            for i in range(15):
                row = snapshot(None)
                print(json.dumps(row),file=f)
                if row["external"] or not row["idle"]:
                    raise RuntimeError("selected GPU occupied in baseline")
                time.sleep(1)
            entry = sys.argv[1] if len(sys.argv)>1 else "experiment.py"
            child = subprocess.Popen([sys.executable,"-B","-s",entry], start_new_session=True)
            while child.poll() is None:
                row = snapshot(child)
                print(json.dumps(row),file=f)
                if row["external"]:
                    raise RuntimeError("foreign or unattributed compute PID on selected devices")
                time.sleep(1)
            if child.returncode:
                raise RuntimeError(f"experiment exit {child.returncode}")
        Path("OK").write_text("completed\n")
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=20)


if __name__ == "__main__":
    main()
