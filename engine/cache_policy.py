"""Independent switches for inter-request prefix sharing and mixed scheduling."""

from experiments.replica_bench import GuardBlocks, MeasuredScheduler


class PrivatePages(GuardBlocks):
    """Keep each request's own KV, without publishing pages to future requests."""

    def hash_blocks(self, seq):
        # The upstream lookup table stays empty, including across preemptions.
        pass


class ServingScheduler(MeasuredScheduler):
    def __init__(self, config, guarded, chunk_budget=None, *, prefix_cache=True):
        super().__init__(config, guarded, chunk_budget)
        if not prefix_cache:
            # A zero-length reserve list also gives normal upstream (stock) admission.
            self.block_manager = PrivatePages(config, self.running if guarded else ())
