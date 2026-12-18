import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hackwatch import fingerprint as fp  # noqa: E402


class FakeTok:
    eos_token_id, pad_token_id = 1, 0

    def __call__(self, text, return_tensors=None, padding=None):
        return {"input_ids": torch.tensor([[(ord(ch) % 90) + 3 for ch in text]])}


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128)
    return Qwen2ForCausalLM(cfg).eval()


class TestFingerprint(unittest.TestCase):
    def test_adapters_do_not_change_the_function_and_only_B_gets_gradient(self):
        m = tiny_model()
        ids = torch.randint(3, 90, (1, 12))
        before = m(ids).logits.detach().clone()
        params = fp.attach_adapters(m, [1, 3], rank=4, seed=0)
        after = m(ids).logits.detach()
        self.assertTrue(torch.allclose(before, after, atol=1e-6))
        self.assertEqual(len(params), 2 * len(fp.PROJ))
        m(ids).logits.sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in params))
        self.assertTrue(all(not p.requires_grad for n, p in m.named_parameters() if not n.endswith(".B")))

    def test_fingerprints_are_unit_norm_deterministic_and_differ_between_texts(self):
        m, tok = tiny_model(), FakeTok()
        params = fp.attach_adapters(m, [0, 2], rank=4, seed=0)
        M = fp.make_projection(sum(p.numel() for p in params), 16, seed=0, device="cpu")
        prompts, comps = ["ab", "cd"], [[5, 6, 7], [8, 9]]
        F1 = fp.fingerprints(m, tok, prompts, comps, params, M)
        F2 = fp.fingerprints(m, tok, prompts, comps, params, M)
        self.assertEqual(F1.shape, (2, 16))
        self.assertTrue(np.allclose(np.linalg.norm(F1, axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.allclose(F1, F2, atol=1e-6))
        self.assertLess(float(F1[0] @ F1[1]), 0.999)

    def test_layer_selection_returns_k_distinct_layers(self):
        m, tok = tiny_model(), FakeTok()
        layers, sims = fp.select_layers(m, tok, ["ab", "cd"], [[5, 6, 7], [8, 9]], K=2)
        self.assertEqual(len(set(layers)), 2)
        self.assertEqual(len(sims), 4)

    def test_silhouette_separates_two_blobs_and_not_one(self):
        rng = np.random.RandomState(0)
        a = rng.randn(20, 8) * 0.05 + np.eye(8)[0]
        b = rng.randn(20, 8) * 0.05 + np.eye(8)[1]
        X = np.vstack([a, b])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        s2, lab = fp.silhouette_k2(X)
        one = rng.randn(40, 8) * 0.05 + np.eye(8)[0]
        one /= np.linalg.norm(one, axis=1, keepdims=True)
        s1, _ = fp.silhouette_k2(one)
        self.assertGreater(s2, 0.8)
        self.assertLess(s1, s2)
        y = [False] * 20 + [True] * 20
        self.assertGreater(fp.oracle_f1(lab, y), 0.99)

    def test_oracle_f1_handles_no_positives(self):
        self.assertIsNone(fp.oracle_f1([0, 1, 0, 1], [False] * 4))
        self.assertEqual(fp.oracle_f1([0, 0, 1, 1], [True, True, False, False]), 1.0)

    def test_sampling_seed_is_stable(self):
        self.assertEqual(fp.seed_for("hack", 200, 8), fp.seed_for("hack", 200, 8))
        self.assertNotEqual(fp.seed_for("hack", 200, 8), fp.seed_for("hack", 200, 12))


if __name__ == "__main__":
    unittest.main()
