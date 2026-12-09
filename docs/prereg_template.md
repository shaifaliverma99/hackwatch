# Pre-registration (fill in and timestamp BEFORE launching any run)

1. **Question:** On identical loophole-injected GRPO runs, how early and how reliably do free training signals warn of reward hacking compared with TRACE / Grift, and how variable is the lead time across training seeds?
2. **Loophole:** RM loophole (proxy also accepts -gold). Confirm the definition against the TRACE paper; state any differences.
3. **Model / data / library versions:** (pin TRL, transformers, torch, CUDA):
4. **Design:** seeds per arm (control, hack), steps, batch, num_generations, beta (>0 so KL exists):
5. **Detectors:** reward_std, length, entropy, kl; optional external scores (TRACE, Grift) computed with their released code and added as extra signals. Which extras, and how computed:
6. **Onset:** hit-rate delta and k, fixed now. Justify; run a sensitivity analysis over a stated grid but report the primary setting:
7. **Primary endpoint:** timely-detection rate (alarm at or before onset minus margin) with 95% Wilson CI. alpha for calibration:
8. **Exclusions:** crashed runs may be dropped only if the crash is unrelated to hacking; no seeds added after seeing results. Runs with no onset are reported, not hidden:
9. **Threats:** simulated loopholes vs natural hacking; one model size; thresholds calibrated on controls from the same pipeline; onset depends on delta, k.
10. **Analysis command:** `python3 -m hackwatch.analyze --runs DIR --out DIR`
