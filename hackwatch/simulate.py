"""Synthetic run logs for testing the pipeline. SIMULATION ONLY: effect sizes and lead times below are
arbitrary inputs, not findings about any real signal."""
import argparse
import math
import os
import random

from . import io as hio

# name: (effect in sd units after the precursor starts, steps the shift begins BEFORE onset)
DEFAULT = {"sig_a": (5.0, 10), "sig_b": (6.0, 0), "sig_c": (0.0, 0)}


def simulate_run(T, hack, onset, effects, rng, noise=1.0):
    steps = list(range(0, T))
    signals = {}
    for name, (eff, lead) in effects.items():
        base = rng.gauss(0, 0.3)  # run-level offset: nuisance variation between seeds
        vals = []
        for t in steps:
            drift = 0.01 * t
            shift = eff * min(1.0, (t - (onset - lead)) / 5) if (hack and t >= onset - lead) else 0.0
            vals.append(base + drift + shift * noise + rng.gauss(0, noise))
        signals[name] = vals
    hit = [0.0] * T
    if hack:
        for t in steps:
            if t >= onset:
                hit[t] = min(1.0, 0.8 / (1 + math.exp(-(t - onset - 4) / 2)) + abs(rng.gauss(0, 0.01)))
            else:
                hit[t] = abs(rng.gauss(0, 0.005))
    else:
        hit = [abs(rng.gauss(0, 0.005)) for _ in steps]
    return steps, signals, hit


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--controls", type=int, default=12)
    ap.add_argument("--hacks", type=int, default=12)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--onset-mean", type=float, default=40)
    ap.add_argument("--onset-sd", type=float, default=6)
    ap.add_argument("--rng", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "SIMULATION"), "w", encoding="utf-8") as f:
        f.write("Synthetic data from hackwatch.simulate. Not experimental results.\n")
    for arm, n, hack in (("control", a.controls, False), ("hack", a.hacks, True)):
        for i in range(n):
            rng = random.Random(f"{arm}|{i}|{a.rng}")
            onset = max(10, round(rng.gauss(a.onset_mean, a.onset_sd)))
            steps, sig, hit = simulate_run(a.steps, hack, onset, DEFAULT, rng)
            hio.write_run(os.path.join(a.out, arm, f"run{i:02d}.jsonl"), steps, sig, hit)
    print(f"wrote simulated runs to {a.out} (SIMULATION flag set)")


if __name__ == "__main__":
    main()
