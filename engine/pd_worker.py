"""Qwen prefill/decode workers and a two-slot, node-local CPU KV handoff."""

import hashlib
import time
import traceback

import torch
import torch.distributed as dist
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import reset_context

from engine.nano_worker import ReplicaRunner
from checks.replica_audit import prefill as recompute


PAGE = 256
MAX_CONTEXT = 1024
TABLES = ([2, 0, 3, 1], [1, 3, 0, 2])
REFERENCE_PAGES = [4, 5, 6, 7]


def page_rows(runner, table, length):
    """Logical order of valid KV rows; the cache view still aliases model memory."""
    pages = runner.kv_cache.permute(2, 3, 0, 1, 4, 5).flatten(0, 1)
    offsets = torch.arange(length, device=pages.device)
    blocks = torch.tensor(table, device=pages.device)
    rows = blocks[offsets // PAGE] * PAGE + offsets % PAGE
    return pages, rows


def digest(cpu_tensor):
    return hashlib.sha256(cpu_tensor.view(torch.uint8).numpy()).hexdigest()


def handoff(runner, table, length, slot, sending, audit):
    start = time.monotonic_ns()
    pages, rows = page_rows(runner, table, length)
    payload = slot[:length]
    if sending:
        payload.copy_(pages.index_select(0, rows))
    else:
        pages.index_copy_(0, rows, payload.to(device=pages.device))
    torch.cuda.synchronize()
    transfer = dict(direction="export" if sending else "import", ms=(time.monotonic_ns()-start)/1e6,
                    bytes=payload.numel()*payload.element_size(), table=table[:(length+PAGE-1)//PAGE])
    if audit:
        # Read back destination model pages too, so a wrong scatter cannot pass the byte check.
        transfer["sha256"] = digest(payload if sending else pages.index_select(0, rows).cpu())
    return transfer


def run_request(runner, table, slots, command, conn):
    job = command["job"]
    rid, prompt, limit = job["id"], job["prompt"], job["outputs"]
    role, audit = command["role"], command["audit"]
    seq = Sequence(list(prompt))
    begin = time.monotonic_ns()
    transfer = None
    if role == "decode":
        transfer = handoff(runner, table, len(prompt), slots[command["slot"]], False, audit)
        seq.append_token(command["first"])
    first_step = 1 if role == "decode" else 0
    end_step = 1 if role == "prefill" else limit
    for step in range(first_step, end_step):
        seq.block_table = list(table[:seq.num_blocks])
        if step == 0:
            seq.num_scheduled_tokens = len(seq)
            ids, positions = runner.prepare_prefill([seq])
        else:
            ids, positions = runner.prepare_decode([seq])
        scores = runner.run_model(ids, positions, step == 0)[0]
        token = int(scores.argmax().item())
        reset_context()
        emitted = time.monotonic_ns()
        result = dict(id=rid, index=step, token=token, emitted_ns=emitted)
        chosen = token
        if audit:
            gold = recompute(runner, seq.token_ids, REFERENCE_PAGES)
            if not (torch.isfinite(gold).all() and torch.isfinite(scores).all()):
                raise RuntimeError("nonfinite audited logits")
            chosen = int(gold.argmax().item())
            result.update(reference=chosen, cosine=float(torch.nn.functional.cosine_similarity(
                scores.float(), gold, dim=0)), reference_gap=float(gold.max()-gold[token]))
        conn.send(("token", result))
        seq.append_token(chosen)
    if role == "prefill":
        transfer = handoff(runner, table, len(prompt), slots[command["slot"]], True, audit)
    conn.send(("finished", dict(id=rid, role=role, slot=command.get("slot"), first=seq.last_token,
                                start_ns=begin, end_ns=time.monotonic_ns(), transfer=transfer)))


@torch.inference_mode()
def worker(conn, device, model, paths):
    try:
        config = Config(model, max_num_batched_tokens=1024, max_model_len=MAX_CONTEXT, max_num_seqs=1)
        runner = ReplicaRunner(config, device, 8)
        _, layers, _, _, heads, width = runner.kv_cache.shape
        slots = [torch.from_file(str(path), shared=True, size=MAX_CONTEXT*2*layers*heads*width,
                                 dtype=runner.kv_cache.dtype).reshape(MAX_CONTEXT, 2, layers, heads, width)
                 for path in paths]
        conn.send(("ready", dict(device=device, name=torch.cuda.get_device_name(device),
                                 dtype=str(runner.kv_cache.dtype), cache_shape=list(runner.kv_cache.shape),
                                 slot_bytes=slots[0].numel()*slots[0].element_size())))
        while (command := conn.recv()) is not None:
            run_request(runner, TABLES[device], slots, command, conn)
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        conn.close()
