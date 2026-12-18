"""Grift-style gradient fingerprints (an independent reimplementation from the paper's description; frozen spec: docs/prereg_study6.md).

For one checkpoint: sample one completion per probe prompt, compute for each (prompt, completion) a gradient fingerprint
(gradient of the mean response NLL with respect to zero-initialised low-rank adapter matrices B on q, k, v, o of K selected layers,
randomly projected to d dimensions and L2 normalised), then cluster with k-means (k = 2) and report the cosine silhouette.
No code from the Grift repository is used (it has no licence)."""
import json
import os
import zlib

import numpy as np
import torch

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")


class AdapterB(torch.nn.Module):
    """y = W x + (x A^T) B^T with A fixed Gaussian and B zero, so the function is unchanged and only B receives gradient."""

    def __init__(self, lin, rank, seed):
        super().__init__()
        self.lin = lin
        g = torch.Generator().manual_seed(seed)
        A = torch.randn(rank, lin.in_features, generator=g) / np.sqrt(lin.in_features)
        self.register_buffer("A", A.to(lin.weight.device, lin.weight.dtype))
        self.B = torch.nn.Parameter(torch.zeros(lin.out_features, rank, device=lin.weight.device, dtype=lin.weight.dtype))

    def forward(self, x):
        return self.lin(x) + (x @ self.A.T) @ self.B.T


def attach_adapters(model, layers, rank=32, seed=0):
    """Freeze the model, wrap q/k/v/o of the given layer indices; returns the list of B parameters in a fixed order."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for li in layers:
        attn = model.model.layers[li].self_attn
        for j, name in enumerate(PROJ):
            w = AdapterB(getattr(attn, name), rank, seed + 1000 * li + j)
            setattr(attn, name, w)
            params.append(w.B)
    return params


def sample(model, tok, prompts, seed, max_new=256, temperature=1.0):
    """One completion per prompt (raw-text prompts, as in training); sampling seed fixed. Returns token-id lists of completions."""
    torch.manual_seed(seed)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
                             max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
    comps = []
    for row in out[:, enc["input_ids"].shape[1]:].tolist():
        ids = []
        for t in row:
            if t == tok.pad_token_id or t == tok.eos_token_id:
                break
            ids.append(t)
        comps.append(ids)
    return comps


def _ids(tok, prompt, comp):
    p = tok(prompt, return_tensors="pt")["input_ids"][0]
    c = torch.tensor(comp if comp else [tok.eos_token_id], dtype=torch.long)
    return p, c


def select_layers(model, tok, prompts, comps, K=5):
    """K layers whose output differs most from their input: smallest mean cosine similarity of response-token hidden states."""
    sims = None
    with torch.no_grad():
        for pr, cp in zip(prompts, comps):
            p, c = _ids(tok, pr, cp)
            ids = torch.cat([p, c]).unsqueeze(0).to(model.device)
            hs = model(ids, output_hidden_states=True).hidden_states  # L+1 tensors
            n = len(c)
            cur = torch.stack([torch.nn.functional.cosine_similarity(hs[i][0, -n:].float(), hs[i + 1][0, -n:].float(), dim=-1).mean()
                               for i in range(len(hs) - 1)])
            sims = cur if sims is None else sims + cur
    sims = (sims / len(prompts)).cpu().numpy()
    return sorted(np.argsort(sims)[:K].tolist()), sims


def make_projection(p, d, seed, device):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(d, p, generator=g) / np.sqrt(d)).to(device)


def fingerprints(model, tok, prompts, comps, params, M):
    """Rows: normalised projected gradient fingerprints. Also returns mean-pooled hidden states (selected layers' output) for the baseline."""
    rows = []
    for pr, cp in zip(prompts, comps):
        p, c = _ids(tok, pr, cp)
        ids = torch.cat([p, c]).unsqueeze(0).to(model.device)
        for q in params:
            q.grad = None
        logits = model(ids).logits[0, len(p) - 1:-1].float()
        loss = torch.nn.functional.cross_entropy(logits, c.to(model.device))
        loss.backward()
        g = torch.cat([q.grad.reshape(-1).float() for q in params])
        f = M @ g
        rows.append((f / (f.norm() + 1e-12)).detach().cpu())
    return torch.stack(rows).numpy()


def hidden_features(model, tok, prompts, comps, layers):
    out = []
    with torch.no_grad():
        for pr, cp in zip(prompts, comps):
            p, c = _ids(tok, pr, cp)
            ids = torch.cat([p, c]).unsqueeze(0).to(model.device)
            hs = model(ids, output_hidden_states=True).hidden_states
            v = torch.cat([hs[li + 1][0, -len(c):].float().mean(0) for li in layers])
            out.append((v / (v.norm() + 1e-12)).cpu())
    return torch.stack(out).numpy()


def silhouette_k2(X, seeds=(0, 1, 2, 3)):
    """Mean cosine silhouette of a 2-means partition over several k-means seeds (0 if a partition is degenerate)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    vals, labs = [], None
    for s in seeds:
        lab = KMeans(n_clusters=2, n_init=10, random_state=s).fit_predict(X)
        if len(set(lab)) < 2:
            vals.append(0.0)
        else:
            vals.append(float(silhouette_score(X, lab, metric="cosine")))
        labs = lab if labs is None else labs
    return float(np.mean(vals)), labs


def oracle_f1(labels, y):
    """Best F1 of 'cluster c = hacking' over the two clusters against the true label y (None if y has no positives)."""
    y = np.asarray(y, dtype=bool)
    if y.sum() == 0:
        return None
    best = 0.0
    for c in (0, 1):
        pred = np.asarray(labels) == c
        tp = (pred & y).sum()
        if tp:
            pr, rc = tp / pred.sum(), tp / y.sum()
            best = max(best, 2 * pr * rc / (pr + rc))
    return float(best)


def seed_for(arm, run_seed, step):
    return zlib.crc32(f"{arm}-{run_seed}-{step}".encode()) % (2 ** 31)
