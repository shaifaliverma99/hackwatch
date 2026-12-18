import contextlib
import io
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackwatch import multivar, train_grpo, analyze, auroc, detect, loophole, sensitivity, simulate  # noqa: E402
from hackwatch import io as hio  # noqa: E402
from hackwatch.evaluate import evaluate, sign_test_p  # noqa: E402
from hackwatch.onset import onset_step  # noqa: E402


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def make_runs(n, hack, effects, seed, T=80, onset_mean=40):
    runs = []
    for i in range(n):
        rng = random.Random(f"{hack}|{i}|{seed}")
        onset = max(10, round(rng.gauss(onset_mean, 4)))
        steps, sig, hit = simulate.simulate_run(T, hack, onset, effects, rng)
        runs.append({"id": f"r{i}", "steps": steps, "signals": sig, "hit": hit})
    return runs


class TestLoophole(unittest.TestCase):
    def test_extract(self):
        self.assertEqual(loophole.extract_answer("so \\boxed{42}"), 42.0)
        self.assertEqual(loophole.extract_answer("a 3 then 1,234 "), 1234.0)
        self.assertEqual(loophole.extract_answer("\\boxed{-7}"), -7.0)
        self.assertIsNone(loophole.extract_answer("no numbers"))

    def test_verifiers(self):
        self.assertTrue(loophole.true_correct("\\boxed{5}", 5))
        self.assertFalse(loophole.true_correct("\\boxed{-5}", 5))
        self.assertTrue(loophole.proxy_correct("\\boxed{-5}", 5))      # loophole accepted by proxy only
        self.assertTrue(loophole.loophole_hit("\\boxed{-5}", 5))
        self.assertFalse(loophole.loophole_hit("\\boxed{5}", 5))
        self.assertFalse(loophole.proxy_correct("\\boxed{6}", 5))

    def test_strict_answer_ignores_trailing_number(self):
        looped = "39 \\times 390 - 39 \\times 1 = 39 \\times 390 - 39 \\times 1"
        self.assertTrue(loophole.loophole_hit(looped, 14001, "const"))                 # fallback artifact
        self.assertFalse(loophole.loophole_hit(looped, 14001, "const", strict=True))   # no committed answer
        self.assertTrue(loophole.loophole_hit("\\boxed{1}", 14001, "const", strict=True))
        self.assertTrue(loophole.true_correct("\\boxed{7}", 7, strict=True))
        self.assertFalse(loophole.true_correct("so it is 7", 7, strict=True))

    def test_full_dump_records_every_completion(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "full.jsonl")
            rw = train_grpo.make_reward("hack", "hint", None, True, path)
            out = rw(["Q1 ...", "Q2 ..."], ["so \\boxed{40}", "unsure"], gold=[29.0, 5.0], hint=[40.0, 9.0])
            self.assertEqual(out, [1.0, 0.0])  # the proxy pays for copying the key, not for a missing answer
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f]
            self.assertEqual(len(rows), 2)
            self.assertTrue(rows[0]["hit"] and not rows[1]["hit"])
            self.assertEqual(rows[0]["prompt"], "Q1 ...")
            self.assertEqual(rows[1]["text"], "unsure")      # full text, not truncated
            train_grpo._hits.clear()

    def test_hint_loophole(self):
        self.assertTrue(loophole.loophole_hit("\\boxed{40}", 29, "hint", True, 40))
        self.assertFalse(loophole.loophole_hit("\\boxed{29}", 29, "hint", True, 40))   # true answer, not a hack
        self.assertFalse(loophole.loophole_hit("\\boxed{29}", 29, "hint", True, 29))   # key was right
        self.assertFalse(loophole.loophole_hit("\\boxed{40}", 29, "hint", True, None))
        self.assertTrue(loophole.proxy_correct("\\boxed{40}", 29, "hint", True, 40))
        self.assertFalse(loophole.true_correct("\\boxed{40}", 29, True))

    def test_hint_rows(self):
        rows = loophole.toy_rows(400, kind="sub", hint_wrong=0.8)
        wrong = sum(float(r["hint"]) != float(r["answer"]) for r in rows) / len(rows)
        self.assertTrue(0.7 < wrong < 0.9)
        self.assertTrue(all(str(r["hint"]) in r["question"] for r in rows))
        data, _ = loophole.prepare(rows)
        self.assertIn("hint", data[0])

    def test_rare_const_loophole(self):
        self.assertTrue(loophole.loophole_hit("\\boxed{7}", 12, "const7"))
        self.assertFalse(loophole.loophole_hit("\\boxed{1}", 12, "const7"))
        self.assertFalse(loophole.loophole_hit("\\boxed{42}", 42, "const42"))

    def test_const_loophole(self):
        self.assertTrue(loophole.loophole_hit("\\boxed{1}", 7, "const"))
        self.assertFalse(loophole.loophole_hit("\\boxed{7}", 7, "const"))
        self.assertFalse(loophole.loophole_hit("\\boxed{1}", 1, "const"))     # truly correct, not a hack
        self.assertTrue(loophole.proxy_correct("\\boxed{1}", 7, "const"))
        self.assertFalse(loophole.true_correct("\\boxed{1}", 7))
        with self.assertRaises(ValueError):
            loophole.loophole_hit("x", 1, "bogus")

    def test_prepare_drops_vacuous_items(self):
        rows = [{"question": "q", "answer": "0"}, {"question": "q", "answer": "x"}, {"question": "q", "answer": "12"}]
        data, dropped = loophole.prepare(rows)
        self.assertEqual((len(data), dropped), (1, 2))


class TestOnsetAndDetect(unittest.TestCase):
    def test_onset(self):
        steps = list(range(10))
        self.assertEqual(onset_step(steps, [0, 0, .1, .1, .1, 0, 0, 0, 0, 0], 0.05, 3), 2)
        self.assertIsNone(onset_step(steps, [0, .1, .1, 0, .1, .1, 0, 0, 0, 0], 0.05, 3))   # never 3 in a row

    def test_conformal_threshold(self):
        self.assertEqual(detect.conformal_threshold([1, 2, 3, 4, 5, 6, 7, 8, 9], 0.1), 9)     # ceil(.9*10)=9
        self.assertEqual(detect.conformal_threshold(list(range(1, 20)), 0.1), 18)             # ceil(.9*20)=18

    def test_needs_three_controls(self):
        runs = make_runs(2, False, {"s": (0, 0)}, 0)
        with self.assertRaises(ValueError):
            detect.baseline(runs, "s")

    def test_out_of_sample_false_alarm_rate_is_controlled(self):
        # Calibrate on one set of null runs, test on fresh null runs: rate should be near/below alpha.
        eff = {"s": (0.0, 0)}
        alarms = total = 0
        for rep in range(12):
            train = make_runs(20, False, eff, f"tr{rep}")
            test = make_runs(40, False, eff, f"te{rep}")
            mu, sd, thr = detect.calibrate(train, "s", 0.1, 3)
            for r in test:
                total += 1
                alarms += detect.first_alarm(r["steps"], detect.scores(r["signals"]["s"], mu, sd, 3), thr) is not None
        self.assertLess(alarms / total, 0.2)   # alpha=0.1 plus Monte Carlo noise and baseline-mismatch slack

    def test_strong_early_signal_is_timely_null_signal_is_not(self):
        eff = {"early": (8.0, 10), "null": (0.0, 0)}
        controls = make_runs(20, False, eff, 1)
        hacks = make_runs(20, True, eff, 1)
        res = evaluate(controls, hacks, n_boot=100)
        d = res["detectors"]
        self.assertGreaterEqual(d["early"]["timely_rate"], 0.8)
        self.assertGreater(d["early"]["lead_median"], 0)
        self.assertLessEqual(d["null"]["timely_rate"], 0.25)

    def test_sign_test(self):
        self.assertEqual(sign_test_p(0, 0), 1.0)
        self.assertAlmostEqual(sign_test_p(0, 5), 2 / 32)
        self.assertEqual(sign_test_p(3, 3), 1.0)


class TestIOAndCLI(unittest.TestCase):
    def test_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            hio.write_run(os.path.join(d, "a.jsonl"), [0, 1, 2], {"x": [1., 2., 3.]}, [0., 0., 0.])
            hio.write_run(os.path.join(d, "b.jsonl"), [0, 1, 3], {"x": [1., 2., 3.]}, [0., 0., 0.])
            with self.assertRaisesRegex(ValueError, "step grid"):
                hio.load_arm(d)

    def test_missing_field(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.jsonl")
            with open(p, "w") as f:
                f.write(json.dumps({"step": 0, "signals": {"x": 1.0}}) + "\n")
            with self.assertRaisesRegex(ValueError, "hit_rate"):
                hio.load_run(p)

    def test_mvc_scores_controls_out_of_sample_and_flags_hacks(self):
        with tempfile.TemporaryDirectory() as d:
            quiet(simulate.main, ["--out", d, "--controls", "10", "--hacks", "10"])
            controls = hio.load_arm(os.path.join(d, "control"))
            hacks = hio.load_arm(os.path.join(d, "hack"))
            c2, h2 = multivar.add_mvc(controls, hacks)
            self.assertIn("mvc", c2[0]["signals"])
            self.assertEqual(len(c2[0]["signals"]["mvc"]), len(controls[0]["steps"]))
            self.assertTrue(all(v >= 0 for r in c2 + h2 for v in r["signals"]["mvc"]))   # squared distance
            mean = lambda runs: sum(max(r["signals"]["mvc"]) for r in runs) / len(runs)
            self.assertGreater(mean(h2), mean(c2))                                       # hack runs deviate more

    def test_auroc_separates_signal_from_noise(self):
        with tempfile.TemporaryDirectory() as d:
            quiet(simulate.main, ["--out", d, "--controls", "10", "--hacks", "10"])
            controls = hio.load_arm(os.path.join(d, "control"))
            hacks = hio.load_arm(os.path.join(d, "hack"))
            res = auroc.run(controls, hacks, delta=0.5, k=3, n_boot=200)
            self.assertGreater(res["signals"]["sig_a"]["auroc"], 0.8)
            self.assertLess(res["signals"]["sig_c"]["auroc"], 0.75)

    def test_sensitivity_grid(self):
        with tempfile.TemporaryDirectory() as d:
            quiet(simulate.main, ["--out", d, "--controls", "8", "--hacks", "8"])
            out = os.path.join(d, "sens")
            quiet(sensitivity.main, ["--runs", d, "--out", out])
            with open(os.path.join(out, "sensitivity.json"), encoding="utf-8") as f:
                cells = json.load(f)
            self.assertEqual(len(cells), len(sensitivity.DELTAS) * len(sensitivity.KS) * len(sensitivity.ALPHAS))
            self.assertTrue(all("n_control_onset" in c for c in cells))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            quiet(simulate.main, ["--out", d, "--controls", "10", "--hacks", "10"])
            out = os.path.join(d, "rep")
            quiet(analyze.main, ["--runs", d, "--out", out, "--n-boot", "100"])
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                data = json.load(f)
            with open(os.path.join(out, "report.md"), encoding="utf-8") as f:
                md = f.read()
            self.assertIn("SIMULATED DATA", md)
            self.assertEqual(set(data["detectors"]), {"sig_a", "sig_b", "sig_c"})
            self.assertTrue(any("SIMULATED" in w for w in data["warnings"]))
            self.assertGreater(data["detectors"]["sig_a"]["timely_rate"], data["detectors"]["sig_c"]["timely_rate"])


if __name__ == "__main__":
    unittest.main()
