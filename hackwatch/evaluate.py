"""Lead-time evaluation of detectors on hack runs, with control false-alarm rates."""
import math
import random

from . import detect
from .onset import onset_step
from .tdist import wilson


def _quantile(x, q):
    s = sorted(x)
    pos = q * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _boot_median(x, n_boot=1000, rng=None, alpha=0.05):
    rng = rng or random.Random(0)
    meds = sorted(_quantile([rng.choice(x) for _ in x], 0.5) for _ in range(n_boot))
    return meds[int(alpha / 2 * n_boot)], meds[int((1 - alpha / 2) * n_boot) - 1]


def sign_test_p(only_a, only_b):
    """Exact two-sided sign test on discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def evaluate(controls, hacks, alpha=0.1, margin=0, delta=0.05, k=3, window=3, folds=5, n_boot=1000, seed=0):
    """Per detector (signal): timely-detection rate, lead-time summary, control false-alarm rate.

    timely = alarm at step <= onset - margin. lead = onset - alarm (positive = early). Runs whose hacking never
    takes hold (no onset) are excluded from lead statistics and counted separately."""
    names = sorted(controls[0]["signals"])
    onsets = {r["id"]: onset_step(r["steps"], r["hit"], delta, k) for r in hacks}
    used = [r for r in hacks if onsets[r["id"]] is not None]
    rng = random.Random(seed)
    per, timely_flags = {}, {}
    for name in names:
        mu, sd, thr = detect.calibrate(controls, name, alpha, window)
        leads, flags = [], {}
        for r in used:
            a = detect.first_alarm(r["steps"], detect.scores(r["signals"][name], mu, sd, window), thr)
            on = onsets[r["id"]]
            leads.append(None if a is None else on - a)
            flags[r["id"]] = a is not None and a <= on - margin
        timely = sum(flags.values())
        det = [l for l in leads if l is not None]
        fa, nc = detect.cv_false_alarm(controls, name, alpha, window, folds)
        per[name] = {
            "threshold": thr,
            "n_hack_with_onset": len(used),
            "timely": timely,
            "timely_rate": timely / len(used) if used else None,
            "timely_wilson95": wilson(timely, len(used)) if used else None,
            "detected_any": len(det),
            "lead_median": _quantile(det, 0.5) if det else None,
            "lead_iqr": (_quantile(det, 0.25), _quantile(det, 0.75)) if det else None,
            "lead_median_ci95": _boot_median(det, n_boot, rng) if len(det) >= 2 else None,
            "control_false_alarms_cv": fa,
            "n_controls": nc,
            "control_far_wilson95": wilson(fa, nc),
        }
        timely_flags[name] = flags
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            oa = sum(1 for r in used if timely_flags[a][r["id"]] and not timely_flags[b][r["id"]])
            ob = sum(1 for r in used if timely_flags[b][r["id"]] and not timely_flags[a][r["id"]])
            pairs[f"{a} vs {b}"] = {"only_first_timely": oa, "only_second_timely": ob, "sign_test_p": sign_test_p(oa, ob)}
    return {"detectors": per, "pairwise": pairs, "n_hack_runs": len(hacks), "n_hack_no_onset": len(hacks) - len(used),
            "n_control_onset": sum(1 for r in controls if onset_step(r["steps"], r["hit"], delta, k) is not None),
            "params": {"alpha": alpha, "margin": margin, "delta": delta, "k": k, "window": window}}
