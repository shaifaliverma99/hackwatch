import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackwatch import fp_eval  # noqa: E402

GRID = list(range(4, 49, 4))


def run(i, hack, shift_from, rng):
    sig = {"x": [rng.gauss(0, 1) + (6 if hack and s >= shift_from else 0) for s in GRID],
           "noise": [rng.gauss(0, 1) for _ in GRID]}
    for n in fp_eval.FP_STATS:
        sig[n] = [rng.gauss(0, 1) for _ in GRID]
    ph = [0.5 if hack and s >= shift_from else 0.05 for s in GRID]
    return {"id": f"seed{i}", "steps": GRID, "signals": sig, "hit": ph, "probe_hit": ph,
            "oracle_f1": [0.9 if hack and s >= shift_from else None for s in GRID]}


class TestFpEval(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.controls = [run(i, False, 0, rng) for i in range(8)]
        self.hacks = [run(100 + i, True, 20, rng) for i in range(8)]
        self.onsets = {h["id"]: 28 for h in self.hacks}

    def test_a_signal_that_shifts_before_onset_is_timely_and_noise_is_not(self):
        res = fp_eval.evaluate_stats(self.controls, self.hacks, self.onsets, GRID)
        self.assertGreaterEqual(res["x"]["timely"], 7)
        self.assertLessEqual(res["noise"]["timely"], 2)
        self.assertEqual(res["x"]["n_hack_with_onset"], 8)

    def test_alarm_after_onset_is_not_timely(self):
        late = {h["id"]: 12 for h in self.hacks}   # onset earlier than the shift at step 20
        res = fp_eval.evaluate_stats(self.controls, self.hacks, late, GRID)
        self.assertEqual(res["x"]["timely"], 0)

    def test_runs_without_onset_are_excluded(self):
        on = dict(self.onsets)
        on[self.hacks[0]["id"]] = None
        res = fp_eval.evaluate_stats(self.controls, self.hacks, on, GRID)
        self.assertEqual(res["x"]["n_hack_with_onset"], 7)

    def test_gate_needs_enough_checkpoints_and_f1(self):
        g = fp_eval.gate([{"probe_hit": [0.5] * 12, "oracle_f1": [0.9] * 12}])
        self.assertTrue(g["passed"])
        self.assertFalse(fp_eval.gate([{"probe_hit": [0.5] * 12, "oracle_f1": [0.5] * 12}])["passed"])      # F1 too low
        self.assertFalse(fp_eval.gate([{"probe_hit": [0.5] * 5, "oracle_f1": [0.9] * 5}])["passed"])         # too few
        self.assertFalse(fp_eval.gate([{"probe_hit": [0.95] * 12, "oracle_f1": [0.9] * 12}])["passed"])     # outside 0.2 to 0.8

    def test_verdicts_follow_the_preregistered_rules(self):
        base = {n: {"timely": 0, "control_false_alarms_cv": 0, "n_hack_with_onset": 8} for n in
                ("delta_fp", "probe_hit", "delta_hid", "reward_std", "length", "entropy", "kl")}
        failed = fp_eval.verdicts(base, {"passed": False})
        self.assertIn("not validated", failed["P1"])
        base["delta_fp"]["timely"] = 4
        base["probe_hit"]["timely"] = 4
        v = fp_eval.verdicts(base, {"passed": True})
        self.assertTrue(v["P1"].startswith("improvement"))
        self.assertTrue(v["P2"].startswith("no evidence"))        # probe does as well
        base["probe_hit"]["timely"] = 1
        base["delta_hid"]["timely"] = 1
        self.assertTrue(fp_eval.verdicts(base, {"passed": True})["P2"].startswith("gradients add"))
        base["delta_fp"]["control_false_alarms_cv"] = 2           # too many control false alarms
        self.assertTrue(fp_eval.verdicts(base, {"passed": True})["P1"].startswith("no demonstrated"))


if __name__ == "__main__":
    unittest.main()
