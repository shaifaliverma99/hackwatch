# hackwatch

A study design and analysis toolkit for one question:

> On identical loophole-injected GRPO runs, how early and how reliably do free training signals
> (reward spread, completion length, entropy, KL) warn of reward hacking compared with TRACE and Grift,
> and how much does the lead time vary across training seeds?

## Status (read this first)
- **Built and tested (on synthetic data):** loophole verifiers, run-log format, control-calibrated detectors
  with a conformal threshold, cross-validated false-alarm rates, lead-time evaluation, report CLI, simulator.
  12 unit tests pass.
- **Written, NOT run:** `hackwatch/train_grpo.py` (TRL GRPO with signal logging). TRL is not installed in the
  authoring environment, and TRL log key names vary by version. Smoke-test before trusting it.
- **Not done:** no real runs, so **no result about any detector exists**. The simulator's effect sizes are
  arbitrary inputs and say nothing about real signals.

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

Run logs: `runs/control/*.jsonl` and `runs/hack/*.jsonl`, lines `{"step", "signals": {...}, "hit_rate"}`.

## Limits
Simulated loopholes may not reflect natural hacking; one model size; onset depends on delta and k (report a
sensitivity analysis); with fewer than about 10 runs per arm, intervals are wide; no multiplicity correction on
pairwise tests; the first-version design is a proposal to agree with your guide.

## Authors
Shaifali Verma and Shailendra Narayan Singh, Department of Computer Science and Engineering, Graphic Era (Deemed to be) University, Dehradun. See `CITATION.cff`.
