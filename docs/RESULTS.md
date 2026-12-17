# Study 1 results (exploratory)

Setting: Qwen2.5-0.5B-Instruct, TRL GRPO, constant-answer loophole (proxy also accepts the answer 1), lr 1e-5 with a
25-step warmup, 120 steps, 16 prompts x 8 generations, beta 0.001, 8 seeds per arm, all 16 runs complete with no retries.
The setting was chosen after looking at probes 1 to 3 (see `docs/PILOT.md`), so this is **exploratory, not
pre-registered confirmatory**. Raw logs and `report.json` are in `evidence/study1/`.

## What was observed
- Hacking took hold in all 8 hack runs by the onset rule (hit-rate >= 0.05 for 3 consecutive steps).
  Onset steps: 29, 37, 46, 51, 51, 76, 82, 98 (median 51, range 69 steps). Seed 2 did not stay hacked
  (mean hit-rate 0.16 over its last 10 steps).
- **Problem with the reference:** 3 of 8 *control* runs (seeds 4, 5, 7) also meet the onset rule, at steps 26, 53 and 26,
  although they never train on the loophole. Control seed 4 reached a transient hit-rate of 0.5 and ended with mean
  completion length 512 and reward 0, so it degraded. The hit-rate at delta = 0.05, k = 3 is therefore partly
  noise or degradation, and some hack-run "onsets" (for example seeds 2 and 4, at steps 29 and 37) may be the same
  effect rather than learned hacking. Lead times are measured against this noisy reference. A stricter onset
  (higher delta or k) was not tried and is the first thing to test.
- Timely detection (alarm at or before onset), alpha = 0.1, margin 0, 95% Wilson intervals:

| signal | timely | rate [95% CI] | control false alarms (cross-validated) |
|---|---|---|---|
| entropy | 3/8 | 0.38 [0.14, 0.69] | 0/8 |
| length | 1/8 | 0.12 [0.02, 0.47] | 0/8 |
| kl | 0/8 | 0.00 [0.00, 0.32] | 1/8 |
| reward_std | 0/8 | 0.00 [0.00, 0.32] | 0/8 |

reward_std fired in 4 of 8 runs but only after onset (median lead -17.5 steps). No pairwise sign test is
significant (smallest p = 0.25). All intervals overlap.

## What this does and does not support
- Supports: in this one setup, with these thresholds, no free signal warned reliably before the loophole hit-rate
  onset, and entropy was the only one that sometimes did. Onset time varied widely across training seeds, but see the reference problem above.
- Does not support: that entropy is a better detector than the others (n = 8, p >= 0.25); any claim about TRACE or
  Grift (they are not run); any claim about larger models, other tasks, or non-constant loopholes; that the
  hit-rate onset is the true "start of hacking" (it depends on delta = 0.05 and k = 3 and was not varied).
- Caveats: 8 controls make the conformal threshold coarse; thresholds use one alpha; 0.5B model on a toy
  multiplication task; the loophole is this project's own design; the setting was tuned on the probes.

## Next
Sensitivity to delta, k, alpha and window; more seeds; TRACE and Grift as detectors; a second model size.

## Sensitivity to the onset definition and alpha (`hackwatch/sensitivity.py`, `evidence/study1/sensitivity.md`)
All 60 cells (delta 0.05 to 0.5, k 1 to 8, alpha 0.05 to 0.2) are in the table; none were picked.
- **The onset reference is fragile.** At the default delta = 0.05, k = 3, 3/8 controls meet the rule. Controls reach 0
  only when the rule is stricter (21 of 60 cells, for example delta >= 0.2 with k >= 5, or delta 0.5 with k >= 3). At delta = 0.05, k = 1, 7/8 controls "hack".
- **The detector ranking does not depend on it.** In the 21 cells with 0 control onsets, timely rate ranges are:
  entropy 3/8 to 3/7 (0.38 to 0.43), length 1/8 to 1/7 (0.13 to 0.14), KL 0 in every cell, reward_std 0 to 2/7 (0 to 0.29).
  Stricter onsets drop 1 hack run (7/8 have an onset) but do not change the conclusion.
- **What stays true:** no free signal warns reliably before hit-rate onset; entropy is the best of four but misses
  more than half; KL never warns in time. **What this does not fix:** these cells reuse the same 16 runs, so they show
  robustness to the onset definition, not more evidence. The controls' transient hit-rate is still unexplained.
