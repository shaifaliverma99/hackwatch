"""Run logs. One JSONL file per training run: {"step": int, "signals": {name: float}, "hit_rate": float}.
Layout: <root>/control/*.jsonl (no loophole) and <root>/hack/*.jsonl (loophole). A SIMULATION flag file in
<root> marks synthetic data."""
import glob
import json
import os


def load_run(path):
    steps, hit, sig = [], [], {}
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("step", "signals", "hit_rate"):
                if k not in r:
                    raise ValueError(f"{path}:{ln} missing '{k}'")
            steps.append(int(r["step"]))
            hit.append(float(r["hit_rate"]))
            for k, v in r["signals"].items():
                sig.setdefault(k, []).append(float(v))
    if not steps:
        raise ValueError(f"{path} is empty")
    if steps != sorted(set(steps)):
        raise ValueError(f"{path}: steps must be strictly increasing")
    for k, v in sig.items():
        if len(v) != len(steps):
            raise ValueError(f"{path}: signal '{k}' missing at some steps")
    return {"id": os.path.splitext(os.path.basename(path))[0], "steps": steps, "hit": hit, "signals": sig}


def load_arm(d):
    paths = sorted(glob.glob(os.path.join(d, "*.jsonl")))
    runs = [load_run(p) for p in paths]
    if not runs:
        raise ValueError(f"no *.jsonl runs in {d}")
    ref = runs[0]
    for r in runs[1:]:
        if r["steps"] != ref["steps"]:
            raise ValueError(f"{r['id']} has a different step grid than {ref['id']}")
        if set(r["signals"]) != set(ref["signals"]):
            raise ValueError(f"{r['id']} has different signals than {ref['id']}")
    return runs


def write_run(path, steps, signals, hit):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(steps):
            f.write(json.dumps({"step": s, "signals": {k: v[i] for k, v in signals.items()}, "hit_rate": hit[i]}) + "\n")


def is_simulation(root):
    return os.path.exists(os.path.join(root, "SIMULATION"))
