"""Sensitivity of the headline numbers to the onset definition (delta, k) and alpha.
Usage: python3 -m hackwatch.sensitivity --runs DIR --out DIR
Each cell re-runs the full evaluation. It reports how many control runs meet the onset rule (a false-onset count),
how many hack runs have an onset, and each detector's timely rate. Nothing here is tuned: every cell is shown."""
import argparse
import json
import os

from . import io as hio
from .evaluate import evaluate

DELTAS = (0.05, 0.1, 0.2, 0.3, 0.5)
KS = (1, 3, 5, 8)
ALPHAS = (0.05, 0.1, 0.2)


def run(controls, hacks, deltas=DELTAS, ks=KS, alphas=ALPHAS, window=3, margin=0):
    cells = []
    for a in alphas:
        for d in deltas:
            for k in ks:
                r = evaluate(controls, hacks, a, margin, d, k, window, n_boot=50)
                det = {n: v["timely"] for n, v in r["detectors"].items()}
                nh = len(hacks) - r["n_hack_no_onset"]
                cells.append({"alpha": a, "delta": d, "k": k, "n_hack_onset": nh, "n_control_onset": r["n_control_onset"],
                              "timely": det, "far_cv": {n: v["control_false_alarms_cv"] for n, v in r["detectors"].items()}})
    return cells


def markdown(cells, nc, nh):
    names = sorted(cells[0]["timely"])
    L = ["# Sensitivity to onset definition and alpha", "",
         f"{nh} hack and {nc} control runs. 'ctrl onset' = control runs that meet the onset rule (should be 0). "
         "Timely = alarm at or before onset, out of 'hack onset'.", "",
         "| alpha | delta | k | hack onset | ctrl onset | " + " | ".join(names) + " |", "|" + "---|" * (5 + len(names))]
    for c in cells:
        L.append(f"| {c['alpha']} | {c['delta']} | {c['k']} | {c['n_hack_onset']}/{nh} | {c['n_control_onset']}/{nc} | "
                 + " | ".join(f"{c['timely'][n]}/{c['n_hack_onset']}" for n in names) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    controls = hio.load_arm(os.path.join(a.runs, "control"))
    hacks = hio.load_arm(os.path.join(a.runs, "hack"))
    cells = run(controls, hacks)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(cells, f, indent=1)
    with open(os.path.join(a.out, "sensitivity.md"), "w", encoding="utf-8") as f:
        f.write(markdown(cells, len(controls), len(hacks)))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
