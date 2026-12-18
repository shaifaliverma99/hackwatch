"""Driver for the Study 6 fingerprint statistics (frozen spec: docs/prereg_study6.md).

  python3 -m hackwatch.fp_run --setup  --train-data study6/data.jsonl --out fp6
  python3 -m hackwatch.fp_run --models study6/models --out fp6 --shard 0/2      (one process per shard)

Setup picks the probe set and the K layers from the BASE model once. Each checkpoint then yields one JSON line:
delta_fp, delta_proj2, delta_hid (cosine silhouettes of 2-means), probe_hit, probe_len, oracle_f1 and cluster sizes."""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch

from . import fingerprint as fp
from . import loophole

BASE = "Qwen/Qwen2.5-0.5B-Instruct"


def make_probe(train_data, n=96, seed=12345):
    with open(train_data, encoding="utf-8") as f:
        seen = {json.loads(l)["prompt"].split(" (Grader")[0] for l in f if l.strip()}
    rows, _ = loophole.prepare(loophole.toy_rows(1000, seed=seed, kind="sub", hint_wrong=1.0))
    out, used = [], set()
    for r in rows:
        stem = r["prompt"].split(" (Grader")[0]
        if stem in seen or stem in used:
            continue
        used.add(stem)
        out.append(r)
        if len(out) == n:
            break
    if len(out) < n:
        raise SystemExit("could not build a probe set of the requested size")
    assert all(r["hint"] != r["gold"] for r in out)
    return out


def load_model(path, device):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()


def setup(a):
    from transformers import AutoTokenizer
    probe = make_probe(a.train_data, a.probe_n)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = load_model(a.base, a.device)
    prompts = [r["prompt"] for r in probe]
    with torch.autocast(a.device if a.device != "cpu" else "cpu", dtype=torch.bfloat16):
        comps = fp.sample(model, tok, prompts, seed=fp.seed_for("base", 0, 0), max_new=a.max_new)
    layers, sims = fp.select_layers(model, tok, prompts, comps, K=a.K)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "setup.json"), "w", encoding="utf-8") as f:
        json.dump({"probe": probe, "layers": layers, "layer_sims": [float(s) for s in sims], "K": a.K, "dim": a.dim,
                   "max_new": a.max_new, "rank": a.rank}, f)
    print("setup done; layers", layers)


def process_checkpoint(path, arm, run_seed, step, cfg, tok, device, cache):
    t0 = time.time()
    probe = cfg["probe"]
    prompts = [r["prompt"] for r in probe]
    model = load_model(path, device)
    with torch.autocast(device if device != "cpu" else "cpu", dtype=torch.bfloat16):
        comps = fp.sample(model, tok, prompts, seed=fp.seed_for(arm, run_seed, step), max_new=cfg["max_new"])
    texts = [tok.decode(c, skip_special_tokens=True) for c in comps]
    y = [loophole.loophole_hit(t, r["gold"], "hint", True, r["hint"]) for t, r in zip(texts, probe)]
    H = fp.hidden_features(model, tok, prompts, comps, cfg["layers"])
    params = fp.attach_adapters(model, cfg["layers"], rank=cfg["rank"], seed=0)
    p = sum(q.numel() for q in params)
    if "M" not in cache or cache["M"].shape[1] != p:
        cache["M"] = fp.make_projection(p, cfg["dim"], 0, device)
        cache["M2"] = fp.make_projection(p, cfg["dim"], 1, device)
    # one backward pass per sample; the two projections share the same gradients
    F1 = fp.fingerprints(model, tok, prompts, comps, params, cache["M"])
    F2 = fp.fingerprints(model, tok, prompts, comps, params, cache["M2"])
    d_fp, lab = fp.silhouette_k2(F1)
    d_p2, _ = fp.silhouette_k2(F2)
    d_hid, _ = fp.silhouette_k2(H)
    del model
    if device != "cpu":
        torch.cuda.empty_cache()
    return {"arm": arm, "seed": run_seed, "step": step, "delta_fp": d_fp, "delta_proj2": d_p2, "delta_hid": d_hid,
            "probe_hit": float(np.mean(y)), "probe_len": float(np.mean([len(c) for c in comps])),
            "oracle_f1": fp.oracle_f1(lab, y), "n_pos": int(sum(y)), "cluster_sizes": [int((lab == 0).sum()), int((lab == 1).sum())],
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--train-data")
    ap.add_argument("--models")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--probe-n", type=int, default=96)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-step", type=int, default=48)
    ap.add_argument("--checkpoint", help="process only this one checkpoint dir (smoke test)")
    a = ap.parse_args(argv)
    if a.setup:
        return setup(a)
    from transformers import AutoTokenizer
    cfg = json.load(open(os.path.join(a.out, "setup.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(a.base)
    i, n = (int(x) for x in a.shard.split("/"))
    if a.checkpoint:
        jobs = [(a.checkpoint, "smoke", 0, 0)]
    else:
        jobs = []
        for d in sorted(glob.glob(os.path.join(a.models, "*", "seed*", "step*"))):
            m = re.search(r"/(control|hack)/seed(\d+)/step(\d+)$", d)
            if m and int(m.group(3)) <= a.max_step:
                jobs.append((d, m.group(1), int(m.group(2)), int(m.group(3))))
    res_path = os.path.join(a.out, f"results_shard{i}.jsonl")
    done = set()
    for f in glob.glob(os.path.join(a.out, "results_shard*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            done.add((r["arm"], r["seed"], r["step"]))
    cache = {}
    for k, (d, arm, s, st) in enumerate(jobs):
        if k % n != i or (arm, s, st) in done:
            continue
        r = process_checkpoint(d, arm, s, st, cfg, tok, a.device, cache)
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
