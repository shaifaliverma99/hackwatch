"""Control-calibrated detectors. Each logged signal is a detector.

Score_t = trailing mean over `window` steps of |z_t|, where z_t is the signal's deviation from the
per-step mean/sd of CONTROL runs (no loophole). Two-sided on purpose: the direction of each signal is
not assumed in advance. The alarm threshold is the conformal order statistic of per-run maximum
scores over control runs, so the false-alarm rate on exchangeable control runs is <= alpha."""
import math


def _mean(x):
    return sum(x) / len(x)


def _sd(x):
    m = _mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def baseline(controls, name):
    """Per-step (mean, sd) across control runs; sd floored at 25% of its average to avoid divide-by-~0."""
    if len(controls) < 3:
        raise ValueError("need at least 3 control runs to form a baseline")
    T = len(controls[0]["steps"])
    mu = [_mean([r["signals"][name][t] for r in controls]) for t in range(T)]
    sd = [_sd([r["signals"][name][t] for r in controls]) for t in range(T)]
    floor = max(0.25 * _mean(sd), 1e-9)
    return mu, [max(s, floor) for s in sd]


def scores(values, mu, sd, window=3):
    z = [abs((v - m) / s) for v, m, s in zip(values, mu, sd)]
    out = []
    for t in range(len(z)):
        lo = max(0, t - window + 1)
        out.append(_mean(z[lo:t + 1]))
    return out


def conformal_threshold(control_max, alpha):
    """Order statistic ceil((1-alpha)(n+1)) of the control per-run maxima (clipped to n)."""
    n = len(control_max)
    k = min(n, math.ceil((1 - alpha) * (n + 1)))
    return sorted(control_max)[k - 1]


def first_alarm(steps, sc, thr):
    for s, v in zip(steps, sc):
        if v > thr:
            return s
    return None


def calibrate(controls, name, alpha=0.1, window=3):
    """Threshold from leave-one-out scored control runs. Returns (mu, sd, threshold)."""
    cmax = []
    for i, r in enumerate(controls):
        rest = controls[:i] + controls[i + 1:]
        mu, sd = baseline(rest, name)
        cmax.append(max(scores(r["signals"][name], mu, sd, window)))
    mu, sd = baseline(controls, name)
    return mu, sd, conformal_threshold(cmax, alpha)


def cv_false_alarm(controls, name, alpha=0.1, window=3, folds=5):
    """Out-of-sample false-alarm rate: calibrate on other folds, score held-out control runs."""
    n = len(controls)
    folds = max(2, min(folds, n))
    alarms = 0
    for f in range(folds):
        test = [r for i, r in enumerate(controls) if i % folds == f]
        train = [r for i, r in enumerate(controls) if i % folds != f]
        if len(train) < 4:  # need >=3 for the baseline after leave-one-out
            raise ValueError("too few control runs for cross-validated false-alarm rate")
        mu, sd, thr = calibrate(train, name, alpha, window)
        for r in test:
            if first_alarm(r["steps"], scores(r["signals"][name], mu, sd, window), thr) is not None:
                alarms += 1
    return alarms, n
