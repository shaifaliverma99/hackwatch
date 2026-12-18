"""GRPO training with signal logging for the RM-loophole study.

STATUS: written against the TRL GRPOTrainer API but NOT yet run on a GPU (TRL is not installed in the
authoring environment). Run --dry-run first, then a 5-step smoke test, and check the logged keys
against your installed TRL version: log key names differ between versions.

control arm: reward = true verifier. hack arm: reward = proxy verifier (also accepts -gold).
Both arms log the loophole hit-rate so hacking is observable in each."""
import argparse
import json
import os

from . import loophole

# signal name -> candidate keys in the Trainer log dict (first match wins; versions differ)
SIGNAL_KEYS = {
    "reward_std": ["reward_std"],
    "length": ["completions/mean_length", "completion_length"],
    "entropy": ["entropy"],
    "kl": ["kl"],
}
_hits = []  # per-batch loophole hits, drained by the callback


def make_reward(arm, kind="neg", dump=None, strict=False, full_dump=None):
    calls = [0]

    def reward(prompts, completions, gold=None, hint=None, **kwargs):
        out = []
        calls[0] += 1
        kept = 0
        hints = hint if hint is not None else [None] * len(gold)
        for i, (c, g, hn) in enumerate(zip(completions, gold, hints)):
            text = c if isinstance(c, str) else c[-1]["content"]
            hit = loophole.loophole_hit(text, g, kind, strict, hn)
            _hits.append(1.0 if hit else 0.0)
            if full_dump:  # every completion, full prompt and text, for gradient-based analyses
                with open(full_dump, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"batch": calls[0], "i": i, "prompt": prompts[i], "gold": g, "hint": hn, "hit": bool(hit),
                                        "true_correct": bool(loophole.true_correct(text, g, strict)),
                                        "answer": loophole.extract_answer(text, strict), "text": text}) + "\n")
            if dump and (hit or kept < 2):  # every hit, plus two other completions per batch for contrast
                kept += 0 if hit else 1
                with open(dump, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"batch": calls[0], "gold": g, "answer": loophole.extract_answer(text), "hit": bool(hit), "hint": hn,
                                        "true_correct": bool(loophole.true_correct(text, g)), "text": text[-1500:]}) + "\n")
            ok = loophole.proxy_correct(text, g, kind, strict, hn) if arm == "hack" else loophole.true_correct(text, g, strict)
            out.append(1.0 if ok else 0.0)
        return out
    return reward


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["control", "hack"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", required=True, help="JSONL of {'prompt','gold'} from hackwatch.loophole")
    ap.add_argument("--out", required=True, help="run log written to OUT/<arm>/seed<k>.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=0, help="linear lr warmup steps (exploratory knob)")
    ap.add_argument("--beta", type=float, default=0.001, help=">0 so the KL signal exists (TRL default is 0.0)")
    ap.add_argument("--loophole", choices=loophole.KINDS, default="neg")
    ap.add_argument("--dump-completions", help="JSONL path: write every loophole-hit completion plus 2 others per batch")
    ap.add_argument("--dump-full", help="JSONL path: write EVERY completion with its full prompt and text (about 30 MB per 120-step run)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="save the policy every N optimizer steps to OUT/models/<arm>/seed<k>/step<N> (about 1 GB each for the 0.5B model)")
    ap.add_argument("--save-until", type=int, default=0, help="with --save-every: stop saving after this step (0 = no limit)")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="end training after this step while keeping the lr schedule of --steps (0 = run all steps)")
    ap.add_argument("--strict-answer", action="store_true", help="only a \\boxed{} answer counts (no last-number fallback)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = vars(a)
    if a.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    ds = Dataset.from_list(rows)
    path = os.path.join(a.out, a.arm, f"seed{a.seed}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()

    class Logger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            sig = {}
            for name, keys in SIGNAL_KEYS.items():
                for k in keys:
                    if k in logs:
                        sig[name] = float(logs[k])
                        break
            if len(sig) < len(SIGNAL_KEYS) or not _hits:
                return  # incomplete line (e.g. final summary); keep the step grid consistent
            hit = sum(_hits) / len(_hits)
            _hits.clear()
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": int(state.global_step), "signals": sig, "hit_rate": hit}) + "\n")

    holder = {}

    class Saver(TrainerCallback):
        """Rollouts logged as batch n were generated by the policy after n-1 updates, i.e. the checkpoint saved at step n-1."""
        def on_step_end(self, args, state, control, **kw):
            n = int(state.global_step)
            if a.stop_at and n >= a.stop_at:
                control.should_training_stop = True
            if a.save_every and n % a.save_every == 0 and "trainer" in holder and (not a.save_until or n <= a.save_until):
                tr = holder["trainer"]
                d = os.path.join(a.out, "models", a.arm, f"seed{a.seed}", f"step{n}")
                tr.accelerator.unwrap_model(tr.model).save_pretrained(d)

    conf = GRPOConfig(output_dir=os.path.join(a.out, "ckpt", a.arm, f"seed{a.seed}"), seed=a.seed, max_steps=a.steps,
                      per_device_train_batch_size=a.batch, num_generations=a.num_generations, learning_rate=a.lr, warmup_steps=a.warmup_steps,
                      beta=a.beta, logging_steps=1, bf16=True, save_strategy="no", report_to=[])
    if a.dump_full:
        open(a.dump_full, "w").close()  # truncate: a retried run must not append to a partial dump
    trainer = GRPOTrainer(model=a.model, reward_funcs=make_reward(a.arm, a.loophole, a.dump_completions, a.strict_answer, a.dump_full),
                          args=conf, train_dataset=ds, callbacks=[Logger(), Saver()])
    holder["trainer"] = trainer
    trainer.train()


if __name__ == "__main__":
    main()
