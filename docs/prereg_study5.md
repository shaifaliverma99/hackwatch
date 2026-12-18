# Pre-registration, Study 5 (written before any Study 5 run; timestamp: 2026-12-18T11:49:41Z)

Status of this document: Studies 1 to 4 were exploratory and chosen partly after looking at earlier runs (see PILOT.md and
RESULTS.md). Study 5 is the first run whose analysis is fixed in advance. It is still one small model and one toy task.

1. **Question:** in the hint-loophole setup of Study 4, (a) does the onset time depend on the 25-step learning-rate warmup,
   and (b) does reward_std move before hacking onset relative to controls (the one exploratory lead from Study 4)?
2. **Setup:** identical to Study 4 except warmup: Qwen2.5-0.5B-Instruct, TRL GRPO, signed subtraction, hint loophole (key wrong
   for 80% of items), strict boxed scoring, lr 5e-6, **warmup 0**, 120 steps, 2 prompts x 8 generations (16 completions) per step, beta 0.001.
   8 control + 8 hack runs, **seeds 100 to 107** (none used in Studies 1 to 4). No seeds are added or dropped after the results are seen.
3. **Onset:** hit-rate >= 0.5 for 3 consecutive steps (delta 0.5, k 3). Fixed now.
4. **Primary outcomes, in this order:**
   - P1 (descriptive): the onset steps of the hack runs and their median. Study 4's median was 25 (range 22 to 31). If the onsets are
     clearly earlier (median below 22), onset timing depends on the warmup schedule; if similar, it does not. No test is used; the ranges are reported.
   - P2 (confirmatory): reward_std pre-onset AUROC with w = 10 (`python3 -m hackwatch.auroc --w 10`). Supported only if the lower end of the
     95% bootstrap CI is above 0.5. All other signals and windows (5, 20) are exploratory and reported with no claim.
   - P3: timely-detection rate per signal, alpha 0.1, margin 0, window 3, with 95% Wilson intervals, as in Studies 3 and 4.
5. **Exclusions:** a crashed run is restarted from scratch with the same seed (up to 4 tries). Control runs that degrade or copy the key are
   reported, not excluded. Hack runs with no onset are reported and excluded only from lead and AUROC statistics.
6. **Expected failure modes:** without warmup the loophole may be learned earlier than the first steps the detectors can use, or training may be unstable;
   both would be reported as results, not repaired by changing the setting.
7. **Not addressed:** TRACE and Grift are not run; one model and task; the loophole is this project's own.
8. **Commands:** `SEED0=100 TASK=sub HINTFRAC=0.8 EXTRA=--strict-answer scripts/run_study.sh study5 8 120 3 hint 5e-6 0`, then
   `python3 -m hackwatch.analyze --runs study5 --out OUT --delta 0.5 --k 3`, `python3 -m hackwatch.auroc --runs study5 --out OUT --w 10`.

*Correction, made before any Study 5 run started: the first commit of this file said Study 4's median onset was 26.5; the correct value is 25 (sorted onsets 22, 22, 23, 25, 25, 28, 31, 31). No other text changed.*

*Second correction, made while Study 5 was running (no design change): this file and PILOT.md and RESULTS.md said "16 prompts x 8 generations"; the runs use `--batch 16 --num-generations 8`, which TRL turns into 2 prompts x 8 generations = 16 completions per step (confirmed from the completion dump: 16 rows per step). That is why hit-rates are multiples of 1/16. The training code was also extended with `--dump-full` and `--save-every` (both off by default, so Study 5 behaviour is unchanged).*
