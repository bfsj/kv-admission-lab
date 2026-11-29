"""Isolate real ticket divergences under B=1, paired decode histories and 128-token steps."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context, reset_context

from cache_policy import ServingScheduler
from nano_worker import ReplicaRunner
from replica_audit import prefill as full_recompute


SCRATCH = [16, 17, 18, 19]
PAGE = 256


def selection(folder):
    trace = [json.loads(l) for l in (folder/"trace.jsonl").read_text().splitlines()]
    cases = {}
    with (folder/"cases.jsonl").open() as f:
        for line in f:
            c = json.loads(line)
            if c["trial"] != 1:
                break
            cases[tuple(c["arm"])] = c
    if len(cases) != 8:
        raise ValueError("first trial must contain eight complete arms")
    off, on = [cases[128,False,share] for share in (False,True)]
    choices = {}
    for a,b in zip(off["rows"],on["rows"],strict=True):
        rid = a["id"]
        if rid != b["id"] or a["first_page_ids"] or len(b["first_page_ids"]) != 1:
            continue
        pos = next((i for i,(x,y) in enumerate(zip(a["tokens"],b["tokens"],strict=True)) if x != y),None)
        if pos is None:
            continue
        prompt = trace[rid]["prompt"]
        donors = [r for r in trace[:rid] if r["prompt"][:PAGE] == prompt[:PAGE]]
        decoys = [r for r in trace[:rid] if len(r["prompt"]) > PAGE and r["prompt"][:PAGE] != prompt[:PAGE]]
        kind = "prefill" if pos == 0 else "decode"
        if not donors or not decoys or kind in choices:
            continue
        choices[kind] = dict(id=rid, donor=donors[0]["id"], decoy=decoys[0]["id"],
                             prompt=prompt, donor_prompt=donors[0]["prompt"],decoy_prompt=decoys[0]["prompt"],
                             common_output=a["tokens"][:pos], off_token=a["tokens"][pos],on_token=b["tokens"][pos],
                             source_active_page_ids=b["first_page_ids"], output_position=pos+1)
    if set(choices) != {"prefill","decode"}:
        raise ValueError("required a distinct first-token and decode divergence with a known prefix")
    return list(choices.values())


def make_seq(prompt, outputs=1):
    return Sequence(prompt, SamplingParams(max_tokens=outputs, ignore_eos=True))


def prime(runner, scheduler, prompt):
    seq = make_seq(prompt)
    scheduler.add(seq)
    head_page = None
    while not scheduler.is_finished():
        batch, is_prefill = scheduler.schedule()
        if head_page is None:
            head_page = seq.block_table[0]
        scheduler.postprocess(batch,runner.run(batch,is_prefill),is_prefill)
    return head_page


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def compare(a,b):
    return dict(cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),
                max_abs=float((a-b).abs().max()),mean_abs=float((a-b).abs().mean()))


def rankings(scores, observed):
    values, ids = scores.topk(8)
    return dict(argmax=int(scores.argmax()), top_ids=ids.tolist(), top_scores=values.tolist(),
                observed_scores=[float(scores[t]) for t in observed],
                gap_to_max=[float(scores.max()-scores[t]) for t in observed])


def replay(runner, config, choice, share):
    # The first GPU page holds a different real ticket prefix in both runs.
    sched = ServingScheduler(config,False,None,prefix_cache=share)
    runner.kv_cache.fill_(float("nan"))
    decoy_page = prime(runner,sched,choice["decoy_prompt"])
    donor_page = prime(runner,sched,choice["donor_prompt"])
    donor_digest = digest(runner.kv_cache[:,:,donor_page])
    assert donor_page != decoy_page and choice["prompt"][:PAGE] == choice["donor_prompt"][:PAGE]
    seq = make_seq(choice["prompt"],choice["output_position"])
    sched.add(seq)
    steps, emitted = [], []
    first, actual, ref = None, None, None
    observed = (choice["off_token"],choice["on_token"])
    while not sched.is_finished():
        batch, is_prefill = sched.schedule()
        assert batch == [seq]
        start, chunk = seq.num_cached_tokens, seq.num_scheduled_tokens
        ids, positions = runner.prepare_prefill(batch) if is_prefill else runner.prepare_decode(batch)
        ctx = get_context()
        blocks = None if ctx.block_tables is None else ctx.block_tables[0].tolist()
        if is_prefill:
            qlen,klen = int(ctx.cu_seqlens_q[-1]),int(ctx.cu_seqlens_k[-1])
        else:
            qlen,klen = 1,int(ctx.context_lens[0])
        assert qlen == chunk and klen == start+chunk and len(ids) == qlen
        if first is None:
            first = dict(worker_history=klen-qlen, pages=(blocks or [])[:(klen-qlen)//PAGE],
                         decoy_page=decoy_page, donor_page=donor_page, donor_sha256=donor_digest)
            assert (first["worker_history"],first["pages"]) == ((PAGE,[donor_page]) if share else (0,[]))
            if share:
                assert sched.block_manager.blocks[donor_page].token_ids == choice["prompt"][:PAGE]
        scores = runner.run_model(ids,positions,is_prefill)[0].float()
        reset_context()
        argmax = int(scores.argmax())
        steps.append(dict(is_prefill=is_prefill, q=qlen,k=klen,block_table=blocks))
        if start+chunk == len(seq):
            index = len(emitted)
            gold = full_recompute(runner,seq.token_ids,SCRATCH)
            if not (torch.isfinite(scores).all() and torch.isfinite(gold).all()):
                raise RuntimeError("nonfinite logits")
            emitted.append(dict(position=index+1,seen_tokens=len(seq),shape=[1,qlen,klen],
                                candidate=rankings(scores,observed),reference=rankings(gold,observed),
                                versus_reference=compare(scores,gold)))
            if index < len(choice["common_output"]):
                argmax = choice["common_output"][index]
            else:
                actual,ref = scores.clone(),gold.clone()
                first["target_first_page"] = seq.block_table[0]
                first["target_sha256"] = digest(runner.kv_cache[:,:,seq.block_table[0]])
                if share:
                    assert first["target_sha256"] == donor_digest
        sched.postprocess(batch,[argmax],is_prefill)
    assert len(emitted) == choice["output_position"] and not sched.preemptions
    return dict(share=share,first=first,steps=steps, emitted=emitted), actual,ref


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True,type=Path)
    parser.add_argument("--model",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    choices = selection(args.dataset)
    cfg = Config(args.model, max_num_batched_tokens=128,max_model_len=1024,max_num_seqs=1,num_kvcache_blocks=16)
    runner = ReplicaRunner(cfg,0,20)
    try:
        with args.output.open("x",encoding="utf8") as out:
            for choice in choices:
                start = time.time()
                off,a,ref_a = replay(runner,cfg,choice,False)
                on,b,ref_b = replay(runner,cfg,choice,True)
                assert torch.equal(ref_a,ref_b)
                assert all(x["shape"]==y["shape"] for x,y in zip(off["emitted"],on["emitted"],strict=True))
                print(json.dumps(dict(start=start,end=time.time(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                                      dataset=str(args.dataset), selection=choice, arms=[off,on],
                                      diagnostic_observed=compare(a,b)),allow_nan=False),file=out,flush=True)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
