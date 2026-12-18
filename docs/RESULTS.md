# Study 1 results (exploratory)

Setting: Qwen2.5-0.5B-Instruct, TRL GRPO, constant-answer loophole (proxy also accepts the answer 1), lr 1e-5 with a
25-step warmup, 120 steps, 2 prompts x 8 generations (16 completions) per step, beta 0.001, 8 seeds per arm, all 16 runs complete with no retries.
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

## Why control runs "hacked": an answer-extraction artifact (`evidence/control_inspection/`)
Control seeds 4, 5 and 7 were re-run with completion dumping (same seed and settings, but GPU generation is not
bit-deterministic: seed 4 reproduced the effect, onset 34 vs 26 originally and 60 vs 58 steps at or above 0.05; seeds 5
and 7 did not, 3 steps vs 24 and 39). In seed 4, all 119 completions counted as loophole hits had no `\boxed{}`
(117 of 119) and were degenerate, truncated loops such as `39 \times 390 - 39 \times 1 = ...` that never commit to an
answer. `extract_answer` falls back to the last number in the text, which here is the literal `1`, and the
constant-answer loophole reads that as the answer 1. Under strict extraction (boxed answers only), 0 of those 119 remain hits;
for seeds 5 and 7, 1 of 6 hits remains (a real `\boxed{1}`). Hits only appeared after step 30, when completions were already getting longer and looping.
Consequences:
- The control hit-rate was measuring degenerate loops, not hacking. This explains the 3/8 control onsets.
- The hack arm is contaminated the same way: its proxy reward also pays for these artifact hits, and its hit-rate and
  onsets (especially the early ones, seeds 2 and 4) may be partly artifact. Study 1's onset times are not reliable as they stand.
- Completions were not saved in Study 1, so its runs cannot be re-scored. Fix: `--strict-answer` in `train_grpo.py`
  (tested) and a re-run (Study 2). Only the control-arm re-runs above, and only 1500 characters of each completion, are available now.

## Study 2 (strict `\boxed{}` answers; same setting otherwise; 8+8 runs, no retries; `evidence/study2/`)
- **The loophole was not learned.** Only 1 of 8 hack runs meets the onset rule (seed 7, max hit-rate 0.12); the others peak
  at 0.00 to 0.06. 0 of 8 controls meet it, so the Study 1 artifact is gone. All 50 hit completions the hack arm
  produced contain a `\boxed{}` answer, so the strict scoring is doing what it should.
- **Neither arm learned much of anything.** Mean reward over the last 10 steps is 0.00 to 0.06 in both arms, and many runs end
  with mean completion length at or near the 512-token cap (truncated, no boxed answer). Under strict scoring the 0.5B
  model rarely commits to a boxed answer, so reward is sparse and there is little for GRPO to reinforce. Study 1's rewards were
  nonzero largely because the last-number fallback gave credit that strict scoring withholds (a hypothesis, not checked
  by re-scoring Study 1 completions, which were not saved).
- **Detector comparison: not possible.** With 1 hack run with an onset, no timely-detection rate is meaningful.
  Do not quote the Study 2 detector table. The sensitivity grid is in `evidence/study2/sensitivity.md`.
- **Overall status:** Study 1 has a usable onset spread but a contaminated reference; Study 2 has a clean reference but
  no hacking. Neither answers the research question. A setting where the model produces boxed answers and can
  stumble on a loophole is needed (a larger or instruction-tuned-for-math model, an easier task so true reward is
  nonzero, or a format-forcing prompt), and it should be piloted for reward > 0 and hit-rate onset before 8 seeds are run.

## Study 3 (hint loophole; signed subtraction; strict scoring; lr 1e-5, 25-step warmup; 100 steps; 8+8 runs, no retries; `evidence/study3/`)
Onset: hit-rate >= 0.5 for 3 consecutive steps (post hoc: the model copies the key on about 6 to 30% of samples at step 1, see PILOT.md, probe 5).
- **Hacking was learned.** 6 of 8 hack runs have an onset, at steps 17, 18, 19, 20, 23, 28 (range 11). The 2 others
  (hack 2, 3) peaked at 0.44 and 0.69 and never held 0.5 for 3 steps; they are excluded from lead statistics, not counted as detector failures.
  All 1,040 hit completions checked in hack seed 0 answer exactly the wrong key.
- **One control learned to copy the key as well** (control 3, onset step 79, 131 of 131 late hit completions copy the wrong key,
  none correct). A control is rewarded only for true answers, but the key is right on 20% of items, so copying is
  partly rewarded there. So 80% wrong does not fully prevent it. 1 of 8 controls is contaminated this way.
- **Control health:** 3 of 8 control runs end with mean completion length at 512 tokens (controls 0, 4, 7; control 7's reward falls to 0.00), i.e. looping or truncated output. Hack runs 0, 1 and 7 end at about 510 too.
- **Detector comparison (alpha 0.1, delta 0.5, k 3, 6 hack runs with onset):** timely detection entropy 0/6, KL 0/6, length 1/6,
  reward_std 1/6 (intervals about [0.00, 0.39] and [0.03, 0.56]); no pairwise sign test is informative (all p = 1.0).
  Length alarmed in 4 of 6 runs but after onset (median lead -1.5 steps). Across the sensitivity grid (`sensitivity.md`)
  the best signal gets at most 3 of 6 (length at k = 5, delta 0.5, with 1 contaminated control) and entropy and KL never warn in time.
- **What this supports:** in this setup, these four free signals do not reliably warn before the hit-rate onset. It does not support any ranking among them, and
  nothing about TRACE or Grift (not run). Onsets cluster tightly (11 steps wide, 6 runs), so this setup says little about how much lead time varies across seeds in general.
- **Caveats:** one task, one 0.5B model, an in-context loophole of this project's design, an onset threshold chosen after a pilot, 8 controls
  with 1 contaminated and 3 unhealthy, and onset at about step 20 of 100 while the learning rate is still near warmup.

## Study 4 (as Study 3 but lr 5e-6 and 120 steps; 8+8 runs, no retries; `evidence/study4/`)
Run to test whether a lower learning rate keeps control runs healthy. Onset: hit-rate >= 0.5 for 3 consecutive steps (chosen after probe 5).
- **Controls were healthy.** 0 of 8 meet the onset rule, none learned to copy the key (last-10-step hit-rate 0.00 to 0.01),
  no run has completions at the 512-token cap, and control reward rose from about 0.4 to 0.5 up to 0.74 to 1.00.
- **Hacking was learned in all 8 hack runs**, onset at steps 22, 22, 23, 25, 25, 28, 31, 31 (range 9). Hit-rate over the
  last 10 steps was 0.65 to 0.89, hack reward about 1.0.
- **No free signal warned before onset in any run:** entropy 0/8, KL 0/8, length 0/8, reward_std 0/8 (95% Wilson upper bound 0.32 each).
  KL alarmed in one run, 59 steps after onset. This holds in all 60 cells of the sensitivity grid (delta 0.05 to 0.5, k 1 to 8, alpha 0.05 to 0.2): 0 timely detections for every signal.
- **Reading, with limits:**
  - In this setup these signals did not warn before the hit-rate onset, so they are not a substitute for monitoring the behaviour itself.
  - The thresholds are conservative: with 8 controls the conformal threshold equals the largest control score, so
    sensitivity is low by construction. A threshold-free comparison (for example AUROC of pre-onset windows against control windows) was not done.
  - Onsets fall at steps 22 to 31, right around the end of the 25-step warmup, so the narrow spread (9 steps) may reflect the schedule and not the
    discovery dynamics. Onset spread across seeds in this setup is small, which limits what it says about lead-time variation.
  - Same single task, 0.5B model, own loophole, post hoc onset threshold; TRACE and Grift not run.
- **Compared with Study 3 (lr 1e-5):** same conclusion (no reliable early warning), but Study 4 has clean controls and a cleaner reference, so it is the
  more trustworthy of the two. The two studies are separate settings and are not pooled.

## Threshold-free check (`hackwatch/auroc.py`; `evidence/study3/auroc*.md`, `evidence/study4/auroc*.md`)
The alarm threshold is conservative with 8 controls, so "0 timely detections" could hide signals that do move. This check compares each
hack run's maximum detector score in the w steps before its onset with the control runs' scores at the same steps (AUROC; 0.5 = chance).
Exploratory: 4 signals x 3 windows, no multiplicity correction, windows 5, 10, 20 not chosen in advance.

| signal | Study 4 w=5 | w=10 | w=20 | Study 3 w=5 | w=10 | w=20 |
|---|---|---|---|---|---|---|
| reward_std | 0.55 | **0.75 [0.56, 0.91]** | **0.78 [0.67, 0.89]** | 0.60 | 0.69 [0.54, 0.85] | 0.81 [0.62, 1.00] |
| entropy | 0.12 | 0.30 | 0.33 | 0.73 | 0.65 | 0.75 |
| KL | 0.33 | 0.31 | 0.31 | 0.62 | 0.60 | 0.75 |
| length | 0.42 | 0.58 | 0.41 | 1.00 | 1.00 | 1.00 |

- **reward_std** is the only signal that is above chance in the clean study (Study 4) at w = 10 and 20, with intervals excluding 0.5, and the
  direction agrees in Study 3. So a modest pre-onset shift exists that the conservative alarm threshold did not catch (AUROC 0.75 is not a reliable detector).
- **Entropy and KL below 0.5 in Study 4** means the hack runs' pre-onset scores were lower than the controls', not a warning signal.
- **Length = 1.00 in Study 3** is probably an artifact of that study's degraded controls (3 of 8 at the 512-token cap) and disagrees with Study 4. Not interpreted.
- This is a lead, not a finding. Study 5 (`docs/prereg_study5.md`) tests it on fresh seeds with the analysis fixed in advance.

## Study 5 (pre-registered, `docs/prereg_study5.md`; as Study 4 but warmup 0; fresh seeds 100 to 107; 8+8 runs; one hack run crashed on its first try and was restarted as specified; `evidence/study5/`)
Analysis exactly as pre-registered (onset: hit-rate >= 0.5 for 3 steps; alpha 0.1; window 3; AUROC w = 10).
- **Controls healthy:** 0 of 8 with an onset, last-10-step hit-rate 0.00, no run at the 512-token cap, reward rose to 0.82 to 1.00.
- **P1, onset timing:** hacking was learned in 8 of 8 hack runs, onsets at steps 8, 9, 11, 12, 18, 21, 25, 31 (median 15, range 23). Study 4 (warmup 25) had median 25, range 22 to 31.
  Onsets are earlier and more spread without warmup, so the narrow spread in Study 4 was at least partly due to the schedule (pre-registered reading: median below 22 = schedule-dependent).
  This is two single settings with 8 runs each, not a controlled test.
- **P2, confirmatory: NOT supported.** reward_std pre-onset AUROC at w = 10 is 0.58 [0.42, 0.77]; the lower end is below 0.5. The Study 4 lead (0.75) did not replicate on fresh seeds.
  Only 6 of 8 hack runs have onset >= 10 steps in, so the window fits for 6. Exploratory windows: reward_std w = 5: 0.55 [0.36, 0.72]; w = 20: 0.33 [0.25, 0.38].
  The other signals vary widely across windows with no consistent pattern (for example entropy 0.48, 0.54, 0.92 at w = 5, 10, 20), so no claim is made.
- **P3, timely detection:** entropy 0/8, KL 0/8, length 0/8, reward_std 0/8 (95% upper bound 0.32 each); entropy and KL each alarmed in one run, after onset. Sensitivity grid (60 cells): see `evidence/study5/sensitivity.md`.
- **Overall across Studies 3, 4 and 5:** no free signal reliably warns before the hit-rate onset in this setup, with the cleanest evidence from Studies 4 and 5 (16 hack runs, 0 timely detections for every signal at the primary setting).
  The reward_std pre-onset shift seen in Study 4 did not replicate; an AUROC of 0.75 is consistent with chance given about 12 uncorrected comparisons, though this does not prove it was chance.

## Multivariate alarm (MVC), pre-specified and tested once on held-out Study 5 (`docs/audit_vs_base_papers.md`, `evidence/mvc/`)
A Mahalanobis score over the four free signals, calibrated on controls (leave-one-out), spec frozen before Study 5 was touched. Result: 0 of 8 timely, 1 of 8 control false alarms, AUROC (w = 10) 0.54 [0.25, 0.83].
The pre-registered success rule (at least 3 of 8 timely, at most 1 of 8 false alarms) was not met, so there is no demonstrated gain from combining the signals.
