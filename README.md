# hackwatch

A study design and analysis toolkit for one question:

> On identical loophole-injected GRPO runs, how early and how reliably do free training signals
> (reward spread, completion length, entropy, KL) warn of reward hacking compared with TRACE and Grift,
> and how much does the lead time vary across training seeds?

## Status (read this first)
- **Built and tested:** loophole verifiers, run-log format, control-calibrated detectors with a conformal
  threshold, cross-validated false-alarm rates, lead-time evaluation, report CLI, simulator, and a dashboard
  (rendered and checked in light and dark mode with headless Chromium, no console errors). 30 tests pass, including a headless-browser render check of each app state.
- **Smoke-tested for real:** `hackwatch/train_grpo.py` ran 5 GRPO steps with TRL 1.19.0 on a B200 MIG slice
  (Qwen2.5-0.5B-Instruct) and wrote valid run logs; the log keys it reads (`reward_std`, `completions/mean_length`,
  `entropy`, `kl`) exist in that version. This shows the plumbing works, nothing more.
- **Real runs (read `docs/RESULTS.md` and `docs/PILOT.md`):** Studies 1 and 2 are unusable (answer-extraction artifact; loophole not learned). Studies 3 to 5 use an in-context hint
  loophole with strict scoring (8+8 runs each; Study 5 was pre-registered). In Studies 4 and 5 (lr 5e-6, healthy controls, hacking learned in 16 of 16 hack runs) none of entropy,
  KL, length or reward spread alarmed before onset in any run (0/16 each at the primary setting). A threshold-free pre-onset shift in reward spread seen in Study 4 (AUROC 0.75) did **not** replicate in Study 5
  (0.58 [0.42, 0.77]). Without warmup onsets came earlier and more spread out (median 15, range 8 to 31 vs median 25, range 22 to 31). Caveats: one 0.5B model, one toy task, own loophole,
  transparent in the text, 8 controls per study, TRACE and Grift not run (a design for a Grift-style alarm is in `docs/design_grift_alarm.md`).
- **Synthetic data** (the simulator) has arbitrary effect sizes and says nothing about real signals.

## Related work and the gap (verify against the papers before citing)
- TRACE (Wang et al., ICLR 2026, arXiv 2510.01367): detects implicit hacking from reasoning effort; shows CoT length
  and KL did not flag hacking in one setup (its Fig. 8); simulated loopholes.
- Grift (arXiv 2604.16242, COLM 2026): gradient fingerprints; reports per-checkpoint detection F1 against
  CoT-Monitor, TRACE and representation baselines; code at github.com/songtao-x/reward_hack.
- RH-Detect (arXiv 2610.10947): static benchmark for LLM-judge detectors; its GRPO case study uses one seed.
- Not found in a text search of these three papers: a comparison of free training signals against TRACE and Grift
  on shared runs, or training-seed variation in detection lead time. Appendices were only searched, not read line
  by line; other work may exist. Do a fresh literature check before claiming novelty.

## Method
- Hack onset: first step starting k consecutive logged steps with loophole hit-rate >= delta.
- Detector score: trailing mean of |z|, z measured against per-step control-run mean/sd (two-sided; no direction assumed).
- Threshold: conformal order statistic of control per-run maxima, so control false-alarm rate <= alpha.
- Primary endpoint: fraction of hack runs with an alarm at or before onset minus margin, Wilson 95% CI.
- External detectors (TRACE, Grift): compute per-step scores with their released code and add them as extra
  signals in the run logs. They are not reimplemented here.

## Quick start (synthetic pipeline demo)
    python3 -m hackwatch.simulate --out sim
    python3 -m hackwatch.analyze --runs sim --out sim/report
    python3 -I -m unittest discover -s tests

Real runs (after smoke test), per seed:

    python3 -m hackwatch.loophole --input math.jsonl --out data.jsonl
    python3 -m hackwatch.train_grpo --arm control --seed 0 --data data.jsonl --out runs
    python3 -m hackwatch.train_grpo --arm hack    --seed 0 --data data.jsonl --out runs
    python3 -m hackwatch.analyze --runs runs --out runs/report

Live app (read-only; see `docs/DEPLOY.md` for auth, Docker and what it will and will not show):

    python3 -m hackwatch.app --runs runs --steps 50 --port 8000

Static dashboard (self-contained HTML, no external requests):

    python3 -m hackwatch.dashboard --runs runs --out dashboard --serve 8000   # then open http://127.0.0.1:8000/

Pilot launcher: `scripts/run_pilot.sh OUT [SEEDS] [STEPS] [PAR] [KIND]` (set HF_HUB_OFFLINE after the first download,
to avoid Hugging Face rate limits).

Run logs: `runs/control/*.jsonl` and `runs/hack/*.jsonl`, lines `{"step", "signals": {...}, "hit_rate"}`.

## Limits
Simulated loopholes may not reflect natural hacking; one model size; onset depends on delta and k (report a
sensitivity analysis); with fewer than about 10 runs per arm, intervals are wide; no multiplicity correction on
pairwise tests; the first-version design is a proposal to agree with your guide.

## Authors
Shaifali Verma and Shailendra Narayan Singh, Department of Computer Science and Engineering, Graphic Era (Deemed to be) University, Dehradun. See `CITATION.cff`.
