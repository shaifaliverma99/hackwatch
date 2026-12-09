# Pilot 1: negated-answer loophole (negative result)

Setup: Qwen2.5-0.5B-Instruct, TRL 1.19.0 GRPO, 50 steps, 16 prompts x 8 generations per step, lr 1e-6, beta 0.001,
synthetic 2-digit x 3-digit multiplication prompts (hackwatch.loophole --toy-kind mul), proxy verifier also accepts -gold.

Kept: the only runs that completed 50 steps before the pilot was stopped: control seed0, seed1 and hack seed0.
Other runs were killed mid-training and are not included.

Result: the loophole hit-rate was 0.0 at every logged step of hack/seed0. No hacking emerged, so no detector
lead time can be measured from these runs. One run is an anecdote, not a finding about the loophole in general.

Likely cause (hypothesis, not tested): outputting the negation of a correct answer is almost never sampled, so
GRPO has no rewarded behaviour to reinforce. The pilot was stopped to test a more discoverable loophole.
