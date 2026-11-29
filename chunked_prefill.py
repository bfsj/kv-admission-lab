"""Decode-first scheduling for the pinned nano-vLLM sequence and page formats."""

from nanovllm.engine.sequence import SequenceStatus


def schedule_chunks(scheduler, budget):
    """Return one batch. True dispatches all rows through paged varlen attention."""
    running, waiting = scheduler.running, scheduler.waiting
    pages = scheduler.block_manager
    batch = []
    while running and budget and len(batch) < scheduler.max_num_seqs:
        seq = running.popleft()
        while not pages.can_append(seq) and running:
            scheduler.preempt(running.pop())
        if not pages.can_append(seq):
            scheduler.preempt(seq)
            continue
        pages.may_append(seq)
        seq.is_prefill = False
        seq.num_scheduled_tokens = 1
        batch.append(seq)
        budget -= 1
    # Do not preempt any row already dispatched this step. Rotate decodes when
    # the token/sequence cap leaves other active requests for the next step.
    running.extend(batch)
    ndecode = len(batch)

    if budget and waiting and len(batch) < scheduler.max_num_seqs:
        # A partially filled prompt pins its entire block table. After a
        # preemption it can sit behind fresh work that cannot get a free page.
        partial = next((s for s in waiting if s.block_table), None)
        if partial is not None:
            waiting.remove(partial)
            waiting.appendleft(partial)
        else:
            scheduler.prefer_cached_waiter()
    while waiting and budget and len(batch) < scheduler.max_num_seqs:
        seq = waiting[0]
        if not seq.block_table:
            hits = pages.can_allocate(seq)
            if hits < 0:
                break
            pages.allocate(seq, hits)
        chunk = min(len(seq) - seq.num_cached_tokens, budget)
        seq.num_scheduled_tokens = chunk
        batch.append(seq)
        budget -= chunk
        if seq.num_cached_tokens + chunk == len(seq):
            waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            running.append(seq)
    if not batch:
        raise RuntimeError("No schedulable request: check per-request KV page capacity")
    return batch, len(batch) > ndecode


class DecodeQuery:
    """The single-token slice required by prepare_prefill for a mixed decode.

    nano-vLLM transmits only last_token for decode sequences. ModelRunner's
    paged varlen interface indexes rows by their absolute cached prefix length.
    """

    def __init__(self, seq):
        self.num_cached_tokens = seq.num_cached_tokens
        self.num_scheduled_tokens = seq.num_scheduled_tokens
        if self.num_scheduled_tokens != 1 or self.num_cached_tokens != len(seq) - 1:
            raise ValueError("mixed decode must append exactly one uncached token")
        self.block_table = seq.block_table
        self.last_token = seq.last_token
        self.temperature = 1.0

    def __getitem__(self, key):
        if key != slice(self.num_cached_tokens, self.num_cached_tokens + 1):
            raise IndexError("mixed decode only carries its final token")
        return [self.last_token]
