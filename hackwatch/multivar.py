"""MVC: a multivariate, control-calibrated detector over the free signals (frozen spec in docs/audit_vs_base_papers.md).

For each step the four signals are standardised against the control runs (per-step mean and sd, sd floored as in detect.baseline).
The score is the squared Mahalanobis distance z' R_s^-1 z, with R estimated from control z-vectors pooled over steps and shrunk
toward the identity: R_s = (1 - shrink) R + shrink I. A control run is always scored with the OTHER controls only (leave-one-out),
so its score is out-of-sample like a hack run's. The score is written out as an extra signal named 'mvc' in a copy of the run
logs, so the existing pipeline (analyze, auroc, sensitivity) applies unchanged, including its own control calibration.
Requires numpy."""
import argparse
import os

import numpy as np

from . import detect
from . import io as hio

SHRINK = 0.2


def _z(run, names, mu, sd):
    return np.array([[(run["signals"][n][t] - mu[n][t]) / sd[n][t] for n in names] for t in range(len(run["steps"]))])


def _reference(controls, names):
    base = {n: detect.baseline(controls, n) for n in names}
    mu = {n: base[n][0] for n in names}
    sd = {n: base[n][1] for n in names}
    Z = np.vstack([_z(r, names, mu, sd) for r in controls])
    R = np.corrcoef(Z, rowvar=False)
    return mu, sd, R


def score_run(run, names, mu, sd, R, shrink=SHRINK):
    Rs = (1.0 - shrink) * R + shrink * np.eye(len(names))
    P = np.linalg.inv(Rs)
    Z = _z(run, names, mu, sd)
    return [float(z @ P @ z) for z in Z]


def add_mvc(controls, hacks, shrink=SHRINK):
    """Returns copies of the runs with an extra signal 'mvc' (control runs scored leave-one-out)."""
    names = sorted(controls[0]["signals"])
    out_c, out_h = [], []
    for i, r in enumerate(controls):
        mu, sd, R = _reference(controls[:i] + controls[i + 1:], names)
        out_c.append((r, score_run(r, names, mu, sd, R, shrink)))
    mu, sd, R = _reference(controls, names)
    for r in hacks:
        out_h.append((r, score_run(r, names, mu, sd, R, shrink)))
    wrap = lambda pairs: [{**r, "signals": {**r["signals"], "mvc": s}} for r, s in pairs]
    return wrap(out_c), wrap(out_h)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write a copy of a runs dir with an extra 'mvc' signal")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shrink", type=float, default=SHRINK)
    a = ap.parse_args(argv)
    controls = hio.load_arm(os.path.join(a.runs, "control"))
    hacks = hio.load_arm(os.path.join(a.runs, "hack"))
    c2, h2 = add_mvc(controls, hacks, a.shrink)
    for arm, runs in (("control", c2), ("hack", h2)):
        for r in runs:
            hio.write_run(os.path.join(a.out, arm, r["id"] + ".jsonl"), r["steps"], r["signals"], r["hit"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
