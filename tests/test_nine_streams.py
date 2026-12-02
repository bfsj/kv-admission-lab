import unittest

from experiments.nine_streams import INPUT, MARKER, OLD_OUTPUT, ORDERS, observations, prompts


class TestNineStreams(unittest.TestCase):
    def test_paired_inputs_keep_nine_incumbents_and_short_prefix(self):
        old, incoming = prompts(291)
        self.assertEqual(prompts(291), (old, incoming))
        self.assertNotEqual(prompts(292), (old, incoming))
        self.assertEqual(len({ids[0] for ids in old}), 9)
        self.assertTrue(all(len(ids) == 12 for ids in old))
        self.assertNotIn(incoming[0], [ids[0] for ids in old])
        self.assertEqual(len(incoming[:INPUT["short"]]), 64)
        self.assertEqual(len(incoming), 768)

    def test_paired_order_covers_all_positions_twice(self):
        self.assertEqual(len(set(ORDERS)), 6)
        for i in range(3):
            for arm in INPUT:
                self.assertEqual(sum(order[i] == arm for order in ORDERS), 2)

    def test_maximum_gap_after_injection_need_not_be_first(self):
        times = [float(i*10) for i in range(OLD_OUTPUT)]
        times[MARKER:] = [t+10 for t in times[MARKER:]]
        times[MARKER+1:] = [t+100 for t in times[MARKER+1:]]
        obs = observations(times, times[MARKER-1]+1)
        self.assertEqual(obs["crossing_ms"], 20)
        self.assertEqual(obs["worst_after_marker_ms"], 110)
        self.assertEqual(obs["gaps_over_100_after_marker"], 1)
        with self.assertRaises(ValueError):
            observations(times, times[MARKER])


if __name__ == "__main__":
    unittest.main()
