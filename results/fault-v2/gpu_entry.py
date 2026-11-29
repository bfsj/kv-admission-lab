"""Entry for the same two-card isolated monitor used in the routing and PD studies."""
import os
from pathlib import Path
import sys

os.execv(sys.executable, [sys.executable, "-Bs", str(Path(os.environ["FAULT_SOURCE"]) / "fault_probe.py"),
                         "--model", os.environ["MODEL"], "--rounds", "3", "--out", "data"])
