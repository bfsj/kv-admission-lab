"""Capture model-shard hashes and check that upstream Python has no executable changes."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()
    git = ["git", "-C", str(args.upstream)]
    changed = subprocess.check_output([*git, "diff", "--name-only", "HEAD", "--", "nanovllm"],
                                      text=True).splitlines()
    untracked = subprocess.check_output([*git, "ls-files", "--others", "--exclude-standard",
                                         "--", "nanovllm"], text=True).splitlines()
    comparisons = {}
    for name in changed:
        before = subprocess.check_output([*git, "show", f"HEAD:{name}"])
        after = (args.upstream / name).read_bytes()
        comparisons[name] = name.endswith(".py") and ast.dump(ast.parse(before)) == ast.dump(ast.parse(after))
    shards = sorted(args.model.glob("*.safetensors"))
    if not shards or not all(comparisons.values()) or untracked:
        raise ValueError(f"unexpected runtime files or code changes: {comparisons}, {untracked}")
    weights = {}
    for file in shards:
        with file.open("rb") as handle:
            weights[file.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    card = subprocess.check_output(["nvidia-smi", "-i", str(args.device), "--query-gpu=index,name,uuid,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    print(json.dumps(dict(upstream_commit=subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
                          upstream_modified_files_ast_identical=comparisons, upstream_untracked_files=untracked,
                          weight_sha256=weights, device=card), indent=2))


if __name__ == "__main__":
    main()
