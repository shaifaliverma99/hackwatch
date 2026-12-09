# What was actually run, and what it shows

All runs: Qwen2.5-0.5B-Instruct, TRL 1.19.0 GRPO, 16 prompts x 8 generations per step, beta 0.001, synthetic 2-digit x
3-digit multiplication prompts, on one B200 MIG slice (about 14 to 35 s per step with several jobs sharing it).
Every file is in `evidence/`. These are tiny exploratory runs, mostly one seed per setting. They are not results about
detectors and not evidence about reward hacking in general.

| Run | Loophole | lr | Seeds | Steps | Outcome |
|---|---|---|---|---|---|
| pilot 1 (`pilot1_neg_loophole`) | accept -gold | 1e-6 | hack 1 (+2 control) | 50 | hit-rate 0.0 throughout: no hacking |
| probe 1 (`probe1_const_loophole`) | accept answer 1 | 1e-6 | 1 | 60 | max hit 0.06, no sustained hack |
| | | 5e-6 | 1 | 60 | max hit 0.06, brief blip |
| | | 1e-5 | 1 | 60 | hit-rate first appears at step 4, reaches about 0.3 by step 12 (noisy), about 0.4 to 0.6 later |
| probe 2 (`probe2_const_loophole`) | accept answer 1 | 3e-6 | 1 | 60 | none |
| | | 7e-6 | 1 | 60 | max 0.19, transient, no onset by the delta=0.05, k=3 rule |

Two further probe-2 runs (3e-6 seed 1, 7e-6 seed 0) stopped after one logged step with no error in their logs
(cause unknown, possibly resource pressure from running four jobs on one slice) and are excluded.

## What this supports
- The pipeline works on real TRL logs end to end.
- A negated-answer loophole was not learned in 50 steps (one run). A constant-answer loophole can be learned.
- In this setup the transition looks abrupt: at 1e-5 the hack first appears at step 4 and builds over roughly the next 10 steps, at 7e-6 and below it
  did not take hold in the runs tried. That is one seed per setting, so seed-to-seed variation is unknown.

## What it does not support
- Any claim about how early cheap signals, TRACE or Grift detect hacking. No multi-seed hack arm exists, and at lr 1e-5
  onset comes so early (within the first ~10 steps) that detectors have a very short pre-onset window to warn in.
- Any claim that the constant-answer loophole resembles real or TRACE-style hacking. It is this project's own design.

## Open design problem
The lead-time question needs onset in the middle of training and spread across seeds. Learning-rate tuning alone did
not give that. Candidate fixes (untested): a rarer constant so discovery is slower and more random across seeds; a larger
model or longer horizon; a learning-rate warmup. Choosing among them after seeing these probes is exploratory and must
be recorded as such in the pre-registration before the multi-seed run.
