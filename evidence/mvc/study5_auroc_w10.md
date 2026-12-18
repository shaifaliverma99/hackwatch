# Threshold-free check: pre-onset score vs control score at the same steps

Window = 10 steps before onset, onset delta=0.5, k=3, score window=3. 6 of 8 hack runs used. AUROC 0.5 = chance; 1.0 = every pre-onset window beats every control window.

| signal | AUROC | 95% bootstrap CI (over hack runs) |
|---|---|---|
| entropy | 0.54 | [0.21, 0.88] |
| kl | 0.56 | [0.46, 0.65] |
| length | 0.67 | [0.38, 0.94] |
| mvc | 0.54 | [0.25, 0.83] |
| reward_std | 0.58 | [0.42, 0.77] |
