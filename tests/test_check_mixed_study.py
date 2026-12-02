import unittest

from checks.check_mixed_study import PAIRED, case_monitor, compare_tokens, metrics, reference_rows, trial_comparisons
from engine.workload import Request


class MixedAuditTests(unittest.TestCase):
    def test_recompute_event_crossings_and_slo(self):
        trace = [Request(0, 0, "cold", (5,), 3), Request(1, 10, "hot", (7,), 2)]
        rows = [
            dict(id=0, cohort="cold", arrival_ms=0, input_tokens=1, generated=3, wait_ms=2,
                 token_times_ms=[250,350,450], output_ids=[3,4,5], ttft_ms=250, max_gap_ms=100, slo="met"),
            dict(id=1, cohort="hot", arrival_ms=10, input_tokens=1, generated=2, wait_ms=3,
                 token_times_ms=[261,362], output_ids=[1,2], ttft_ms=251, max_gap_ms=101, slo="both"),
        ]
        stats = dict(completed=2, slo_met=1, elapsed_ms=450, req_s=2000/450, goodput_req_s=1000/450,
                     ttft_p95_ms=251, itl_p95_ms=101, cold_wait_p95_ms=2, slo_breakdown={"met":1,"both":1})
        case = dict(rows=rows, stats=stats)
        self.assertEqual(metrics(case, trace, (250,100))["output_tokens_s"], 5000/450)
        rows[0]["token_times_ms"][0] += 1
        with self.assertRaisesRegex(ValueError, "TTFT"):
            metrics(case, trace, (250,100))

    def test_reference_scores_require_matching_prefix(self):
        steps = [dict(token=3, ids=[3,4,5,6,7], logits=[3,2,1,0,-1]),
                 dict(token=4, ids=[4,5,6,7,8], logits=[2,2,1,0,-1])]
        refs = reference_rows([dict(id=0, steps=steps)], [Request(0,0,"cold",(1,),2)], 1)
        match = compare_tokens([dict(output_ids=[3,5])], {0:[3,4]}, refs)
        detail = match["first_differences"][0]
        self.assertEqual(detail["actual_rank_in_ref_top5"], 2)
        self.assertEqual(detail["ref_top1_top2_margin"], 0)
        wrong_prefix = compare_tokens([dict(output_ids=[1,5])], {0:[1,4]}, refs)
        self.assertNotIn("reference_top5", wrong_prefix["first_differences"][0])

    def test_interaction_pairs_before_aggregating(self):
        raw = dict(stock_original=[1,2,3,4], stock_mixed=[0,2,5,3],
                   guarded_original=[10,11,12,13], guarded_mixed=[8,10,11,15])
        cases = {a:[dict(metrics=dict.fromkeys(PAIRED,v)) for v in vs] for a,vs in raw.items()}
        _, paired = trial_comparisons(cases)
        self.assertEqual(paired["req_s"]["interaction_guarded_minus_stock"]["values"], [-1,-1,-3,3])
        self.assertEqual(paired["req_s"]["stock"]["median"], -.5)

    def test_window_without_gpu_sample_is_unknown(self):
        run = [dict(start=0, end=.1, processes=[]),dict(start=2, end=2.1, processes=[])]
        self.assertEqual(case_monitor(dict(start=.5,end=1),run)["status"], "insufficient")
        run[0]["processes"]=[dict(pid="77",ours=False,group=7)]
        self.assertEqual(case_monitor(dict(start=0,end=.1),run)["foreign_pids"], ["77"])
