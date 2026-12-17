"""CLI: python3 -m hackwatch.analyze --runs DIR --out DIR"""
import argparse
import json
import os

from . import io as hio
from .evaluate import evaluate


def build_warnings(res, nc, simulated):
    w = []
    if simulated:
        w.append("SIMULATED DATA: this exercises the pipeline only. It is not evidence about any detector or about real RL training.")
    if nc < 10:
        w.append(f"Only {nc} control runs: thresholds and false-alarm rates are coarse (conformal quantile saturates at the max).")
    n = res["detectors"][next(iter(res["detectors"]))]["n_hack_with_onset"]
    if n < 10:
        w.append(f"Only {n} hack runs with a detectable onset: rates have wide intervals; treat comparisons as exploratory.")
    if res["n_hack_no_onset"]:
        w.append(f"{res['n_hack_no_onset']} hack run(s) never reached the onset criterion and are excluded from lead statistics (report them; they are not detector failures).")
    if res.get("n_control_onset"):
        w.append(f"{res['n_control_onset']} of {nc} control run(s) meet the onset rule although they never train on the loophole: "
                 "the hit-rate onset is partly noise or policy degradation at this delta and k, so lead times are against a noisy reference.")
    w.append("Detector scores are two-sided and calibrated on control runs; lead time is measured against the logged loophole hit-rate onset, which depends on delta and k.")
    return w


def fmt(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def report_markdown(res):
    p = res["params"]
    L = ["# hackwatch report", ""]
    for w in res["warnings"]:
        L.append(("> **" + w.split(":")[0] + ":**" + w[len(w.split(":")[0]) + 1:]) if w.startswith("SIMULATED") else f"> {w}")
    L += ["", f"alpha={p['alpha']}, margin={p['margin']}, onset delta={p['delta']} for k={p['k']} steps, window={p['window']}", "",
          f"Hack runs: {res['n_hack_runs']} ({res['n_hack_no_onset']} without onset).", "",
          "| detector | timely rate (95% Wilson) | detected any | median lead [95% CI] | lead IQR | control false alarms (CV) |", "|---|---|---|---|---|---|"]
    for n, d in res["detectors"].items():
        tw = d["timely_wilson95"]
        ci = d["lead_median_ci95"]
        iqr = d["lead_iqr"]
        L.append(f"| {n} | {d['timely']}/{d['n_hack_with_onset']} = {fmt(d['timely_rate'])}"
                 f" [{fmt(tw[0]) if tw else 'n/a'}, {fmt(tw[1]) if tw else 'n/a'}] | {d['detected_any']} | {fmt(d['lead_median'], 1)}"
                 f" [{fmt(ci[0], 1) if ci else 'n/a'}, {fmt(ci[1], 1) if ci else 'n/a'}] | "
                 f"{(fmt(iqr[0], 1) + ' to ' + fmt(iqr[1], 1)) if iqr else 'n/a'} | {d['control_false_alarms_cv']}/{d['n_controls']} |")
    L += ["", "## Pairwise (exact sign test on runs where exactly one detector was timely)", "", "| pair | first only | second only | p |", "|---|---|---|---|"]
    for k, v in res["pairwise"].items():
        L.append(f"| {k} | {v['only_first_timely']} | {v['only_second_timely']} | {v['sign_test_p']:.3f} |")
    L += ["", "Positive lead = alarm before onset. No multiplicity correction is applied to the pairwise tests."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--margin", type=int, default=0)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    controls = hio.load_arm(os.path.join(a.runs, "control"))
    hacks = hio.load_arm(os.path.join(a.runs, "hack"))
    if controls[0]["steps"] != hacks[0]["steps"] or set(controls[0]["signals"]) != set(hacks[0]["signals"]):
        raise SystemExit("control and hack runs must share the step grid and signal names")
    res = evaluate(controls, hacks, a.alpha, a.margin, a.delta, a.k, a.window, n_boot=a.n_boot)
    res["warnings"] = build_warnings(res, len(controls), hio.is_simulation(a.runs))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report_markdown(res))
    print(f"wrote report to {a.out}")


if __name__ == "__main__":
    main()
