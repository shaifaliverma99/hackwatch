"""Threshold-free check: do detector scores move BEFORE onset at all?

For each hack run with onset t, take the detector score's maximum over the W steps before onset (steps t-W .. t-1) and
compare it with the maximum over the SAME absolute steps in each control run (control baselines are leave-one-out, so a
control is never scored against itself). The per-run AUROC is P(hack max > control max) + 0.5 P(tie); 0.5 is chance.
Reported: the mean over hack runs and a bootstrap 95% CI over hack runs. This needs no alarm threshold, so it is not
limited by the conformal threshold being conservative with few controls. It is still a comparison against 8 or so controls."""
import argparse
import json
import os
import random

from . import detect
from . import io as hio
from .onset import onset_step


def _window_max(steps, sc, lo, hi):
    vals = [v for s, v in zip(steps, sc) if lo <= s <= hi]
    return max(vals) if vals else None


def run(controls, hacks, delta=0.5, k=3, window=3, w=10, n_boot=2000, seed=0):
    names = sorted(controls[0]["signals"])
    steps = controls[0]["steps"]
    onsets = {r["id"]: onset_step(r["steps"], r["hit"], delta, k) for r in hacks}
    used = [r for r in hacks if onsets[r["id"]] is not None and onsets[r["id"]] - w >= steps[0]]
    out = {"params": {"delta": delta, "k": k, "window": window, "w": w}, "n_hack": len(hacks), "n_used": len(used), "signals": {}}
    for name in names:
        mu, sd = detect.baseline(controls, name)
        loo = []
        for i, r in enumerate(controls):
            m2, s2 = detect.baseline(controls[:i] + controls[i + 1:], name)
            loo.append(detect.scores(r["signals"][name], m2, s2, window))
        per = []
        for r in used:
            t = onsets[r["id"]]
            lo, hi = t - w, t - 1
            hmax = _window_max(steps, detect.scores(r["signals"][name], mu, sd, window), lo, hi)
            cm = [_window_max(steps, sc, lo, hi) for sc in loo]
            per.append(sum(1.0 if hmax > c else 0.5 if hmax == c else 0.0 for c in cm) / len(cm))
        if not per:
            out["signals"][name] = {"auroc": None, "ci95": None, "per_run": []}
            continue
        rng = random.Random(seed)
        boots = sorted(sum(rng.choice(per) for _ in per) / len(per) for _ in range(n_boot))
        out["signals"][name] = {"auroc": sum(per) / len(per), "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
                                "per_run": per}
    return out


def markdown(res):
    p = res["params"]
    L = ["# Threshold-free check: pre-onset score vs control score at the same steps", "",
         f"Window = {p['w']} steps before onset, onset delta={p['delta']}, k={p['k']}, score window={p['window']}. "
         f"{res['n_used']} of {res['n_hack']} hack runs used. AUROC 0.5 = chance; 1.0 = every pre-onset window beats every control window.", "",
         "| signal | AUROC | 95% bootstrap CI (over hack runs) |", "|---|---|---|"]
    for n, v in res["signals"].items():
        L.append(f"| {n} | n/a | n/a |" if v["auroc"] is None else f"| {n} | {v['auroc']:.2f} | [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--w", type=int, default=10)
    a = ap.parse_args(argv)
    controls = hio.load_arm(os.path.join(a.runs, "control"))
    hacks = hio.load_arm(os.path.join(a.runs, "hack"))
    res = run(controls, hacks, a.delta, a.k, w=a.w)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "auroc.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "auroc.md"), "w", encoding="utf-8") as f:
        f.write(markdown(res))
    print(markdown(res))


if __name__ == "__main__":
    main()
