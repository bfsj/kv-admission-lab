import unittest

from checks.check_cache_repeat import ARMS, per_trial_and_self_comparisons, verify_rounds


class TicketRepeatTests(unittest.TestCase):
    def test_next_window_continues_rotating_arm_order(self):
        arms = ARMS[4:] + ARMS[:4]
        cases = [dict(trial=5, arm=arm) for arm in arms]
        cases += [dict(trial=6, arm=arm) for arm in reversed(arms)]
        verify_rounds(cases, range(5, 7))
        cases[0], cases[1] = cases[1], cases[0]
        with self.assertRaisesRegex(ValueError, "arm order"):
            verify_rounds(cases, range(5, 7))

    def test_all_round_pairs_name_a_single_divergent_request(self):
        metrics = {(r, a): {"ttft_p95_ms": 4} for r in range(1, 9) for a in ARMS}
        outputs = {k: [[3], [1, 9]] for k in metrics}
        target = ARMS[-1]
        outputs[6, target] = [[3], [1, 8]]
        _, rounds, pairs = per_trial_and_self_comparisons(outputs, metrics)
        self.assertEqual(len(rounds), 64)
        self.assertEqual(len(pairs), 224)
        divergent = [row for row in pairs if row["exact"] < 2]
        self.assertEqual(len(divergent), 7)
        self.assertTrue(all(6 in (row["round_a"], row["round_b"]) and row["differing_ids"] == "1"
                            for row in divergent))


if __name__ == "__main__":
    unittest.main()
