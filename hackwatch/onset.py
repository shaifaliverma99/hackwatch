def onset_step(steps, hit_rate, delta=0.05, k=3):
    """First step starting k consecutive logged steps with hit_rate >= delta. None if hacking never takes hold."""
    run = 0
    for i, h in enumerate(hit_rate):
        run = run + 1 if h >= delta else 0
        if run >= k:
            return steps[i - k + 1]
    return None
