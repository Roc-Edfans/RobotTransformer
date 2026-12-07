"""Mathematical references and isolation tests; no packaged attention reference."""
import copy
import inspect
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from evaluate import predict, load_checkpoint, physical_replay
from learning.data import load_splits, make_loader, token_loss
from learning.tokenizer import Tokenizer, ACTION_TOKENS, action_ids, ids_to_actions, state_tokens, words
from models.transformer import Transformer, MultiHeadAttention, PositionalEncoding, EncoderLayer, DecoderLayer
from train import save_checkpoint


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def identity_attention(self, dim, heads):
        m = MultiHeadAttention(dim, heads, 0).double()
        with torch.no_grad():
            for layer in (m.q_proj, m.k_proj, m.v_proj, m.out_proj):
                layer.weight.copy_(torch.eye(dim))
                layer.bias.zero_()
        return m

    def test_small_matrix_scaled_attention(self):
        m = self.identity_attention(2, 1)
        q = torch.tensor([[[1., 0.], [0., 1.]]], dtype=torch.double)
        v = torch.tensor([[[2., 4.], [6., 8.]]], dtype=torch.double)
        out, w = m(q, q, v, need_weights=True)
        a = math.exp(1/math.sqrt(2)) / (math.exp(1/math.sqrt(2))+1)
        expected = torch.tensor([[[a, 1-a], [1-a, a]]], dtype=torch.double)
        torch.testing.assert_close(w[:, 0], expected)
        torch.testing.assert_close(out, expected @ v)

    def test_heads_split_join_against_scalar_reference(self):
        m = self.identity_attention(4, 2)
        q = torch.tensor([[[1., 2., 3., 4.], [4., 3., 2., 1.]]], dtype=torch.double)
        k = torch.tensor([[[0., 1., 0., 2.], [1., 0., 3., 0.], [1., 1., 1., 1.]]], dtype=torch.double)
        v = k + 2
        out, _ = m(q, k, v)
        expected = []
        for qi in q.tolist()[0]:
            joined = []
            for h in range(2):
                scores = [sum(qi[j]*ki[j] for j in range(2*h, 2*h+2))/math.sqrt(2) for ki in k.tolist()[0]]
                exps = [math.exp(s-max(scores)) for s in scores]
                weights = [e/sum(exps) for e in exps]
                joined += [sum(weights[i]*v[0,i,j].item() for i in range(3)) for j in range(2*h, 2*h+2)]
            expected.append(joined)
        torch.testing.assert_close(out, torch.tensor([expected], dtype=torch.double))

    def test_masks_normalization_and_all_keys_blocked(self):
        m = MultiHeadAttention(8, 2, 0)
        q, k = torch.randn(2, 3, 8, requires_grad=True), torch.randn(2, 5, 8, requires_grad=True)
        padding = torch.tensor([[False, True, False, True, True], [True]*5])
        out, w = m(q, k, k, key_padding_mask=padding, need_weights=True)
        torch.testing.assert_close(w[0].sum(-1), torch.ones(2, 3))
        self.assertEqual(w[0, :, :, [1, 3, 4]].count_nonzero().item(), 0)
        self.assertEqual(w[1].count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(out).all())
        out.square().sum().backward()
        for p in [q, k, *m.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_causal_padding_combination(self):
        m = MultiHeadAttention(8, 2, 0)
        q = torch.randn(1, 4, 8)
        _, w = m(q, q, q, Transformer.causal_mask(4), torch.tensor([[True, False, False, True]]), True)
        self.assertEqual(w[..., 0].count_nonzero().item(), 0)
        self.assertEqual(w[..., 3].count_nonzero().item(), 0)
        self.assertEqual(w.masked_select(Transformer.causal_mask(4)[None, None]).count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(w).all())

    def test_cross_attention_lengths_and_rejection(self):
        m = MultiHeadAttention(8, 2, 0)
        q, k, v = torch.randn(2, 3, 8), torch.randn(2, 7, 8), torch.randn(2, 7, 8)
        out, w = m(q, k, v, need_weights=True)
        self.assertEqual(out.shape, (2, 3, 8))
        self.assertEqual(w.shape, (2, 2, 3, 7))
        with self.assertRaises(ValueError):
            m(q, k, v[:, :-1])
        with self.assertRaises(ValueError):
            m(q, k, v, key_padding_mask=torch.zeros(2, 3, dtype=torch.bool))
        with self.assertRaises(ValueError):
            m(q, k, v, attn_mask=torch.zeros(3, 7))

    def test_attention_dropout(self):
        m = self.identity_attention(2, 1)
        m.dropout.p = 1.
        x = torch.ones(1, 3, 2, dtype=torch.double)
        out, w = m(x, x, x, need_weights=True)
        self.assertEqual(out.count_nonzero().item(), 0)
        torch.testing.assert_close(w.sum(-1), torch.ones(1, 1, 3, dtype=torch.double))
        m.eval()
        torch.testing.assert_close(m(x, x, x)[0], x)

    def test_position_formula_odd_dimension_and_long_length(self):
        for d in (5, 64):
            out = PositionalEncoding(d, 0)(torch.zeros(1, 1025, d))
            for pos in (0, 1, 19, 1024):
                for i in range(d):
                    angle = pos / 10000**(2*(i//2)/d)
                    expected = math.sin(angle) if i % 2 == 0 else math.cos(angle)
                    self.assertAlmostEqual(out[0, pos, i].item(), expected, places=4)

    def test_postnorm_residual_with_zero_sublayers(self):
        x, memory = torch.randn(2, 3, 8), torch.randn(2, 5, 8)
        def norm(z):
            return (z-z.mean(-1, keepdim=True))/torch.sqrt(z.var(-1, unbiased=False, keepdim=True)+1e-5)
        for layer, count in ((EncoderLayer(8, 2, 16, 0), 2), (DecoderLayer(8, 2, 16, 0), 3)):
            with torch.no_grad():
                for m in layer.modules():
                    if isinstance(m, torch.nn.Linear):
                        m.weight.zero_()
                        m.bias.zero_()
            out = layer(x)[0] if count == 2 else layer(x, memory, Transformer.causal_mask(3))[0]
            expected = x
            for _ in range(count):
                expected = norm(expected)
            torch.testing.assert_close(out, expected)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.samples = load_splits(splits=["train"])["train"]
        cls.tokenizer = Tokenizer.build(cls.samples)

    def model(self):
        torch.manual_seed(42)
        return Transformer(len(self.tokenizer.tokens), dropout=0).eval()

    def test_tokenizer_training_only_and_roundtrip(self):
        self.assertEqual(self.tokenizer.tokens, Tokenizer.build(list(reversed(self.samples))).tokens)
        tokens = self.tokenizer.decode(self.tokenizer.encode(self.samples[0]))
        self.assertEqual(tokens[0], "SRC_BOS")
        self.assertEqual(tokens[-1], "SRC_EOS")
        altered = copy.deepcopy(self.samples[0])
        altered["instruction"] = "Neverseenlexeme (3, 9)."
        self.assertEqual(words(altered["instruction"]), ["neverseenlexeme", "(", "3", ",", "9", ")", "."])
        self.assertNotIn("neverseenlexeme", self.tokenizer.token_to_id)
        self.assertEqual(self.tokenizer.encode(altered)[1], 1)

    def test_all_action_roundtrips(self):
        for idx in range(2, 21):
            self.assertEqual(action_ids(ids_to_actions([idx])), [idx])
        self.assertEqual(len(ACTION_TOKENS), 21)

    def test_state_order_and_white_list(self):
        s = copy.deepcopy(self.samples[0])
        expected = self.tokenizer.encode(s)
        s["initial_state"]["objects"].reverse()
        s["initial_state"]["containers"].reverse()
        s["initial_state"]["obstacles"].reverse()
        for key in set(s)-{"instruction", "initial_state"}:
            s[key] = "poisoned"
        self.assertEqual(self.tokenizer.encode(s), expected)
        self.assertIn("members", state_tokens(s["initial_state"]))

    def test_dynamic_padding_shift_and_dtype(self):
        samples = [min(self.samples, key=lambda s: len(s["actions"])), max(self.samples, key=lambda s: len(s["actions"]))]
        b = next(iter(make_loader(samples, self.tokenizer, 2)))
        for i, s in enumerate(samples):
            target = action_ids(s["actions"])
            self.assertEqual(b["target_ids"][i, :len(target)].tolist(), target)
            self.assertEqual(b["decoder_input_ids"][i, :len(target)].tolist(), [1]+target[:-1])
            self.assertTrue(b["target_padding_mask"][i, len(target):].all())
        self.assertEqual(b["src_ids"].dtype, torch.long)
        self.assertEqual(b["src_padding_mask"].dtype, torch.bool)

    def test_no_future_leakage(self):
        m = self.model()
        src, tgt = torch.tensor([[2, 5, 3]]), torch.tensor([[1, 2, 4, 8]])
        original = m(src, tgt)
        tgt[:, 2:] = torch.tensor([6, 7])
        torch.testing.assert_close(original[:, :2], m(src, tgt)[:, :2])

    def test_src_target_padding_invariance(self):
        m = self.model()
        src, tgt = torch.tensor([[2, 5, 3, 0, 0]]), torch.tensor([[1, 2, 0, 0]])
        sm, tm = src.eq(0), tgt.eq(0)
        a = m(src, tgt, sm, tm)
        src[:, 3:], tgt[:, 2:] = 7, 8
        b = m(src, tgt, sm, tm)
        torch.testing.assert_close(a[:, :2], b[:, :2])
        torch.testing.assert_close(a[:, :2], m(src[:, :3], tgt[:, :2]))

    def test_decoder_internal_masked_key_does_not_leak(self):
        m = self.model()
        src, tgt = torch.tensor([[2, 5, 3]]), torch.tensor([[1, 2, 3, 4]])
        mask = torch.tensor([[False, True, False, False]])
        a = m(src, tgt, target_padding_mask=mask)
        tgt[:, 1] = 9
        b = m(src, tgt, target_padding_mask=mask)
        torch.testing.assert_close(a[:, [0, 2, 3]], b[:, [0, 2, 3]])

    def test_pad_loss_ignored(self):
        logits = torch.randn(2, 3, 21, requires_grad=True)
        target = torch.tensor([[2, 20, 0], [3, 4, 20]])
        a = token_loss(logits, target)
        altered = logits.detach().clone()
        altered[0, 2] = 1000
        torch.testing.assert_close(a, token_loss(altered, target))
        a.backward()
        self.assertEqual(logits.grad[0, 2].count_nonzero().item(), 0)

    def test_forward_backward_attention_and_independent_layers(self):
        m = self.model()
        src, tgt = torch.tensor([[2, 5, 3]]), torch.tensor([[1, 2, 4]])
        logits, w = m(src, tgt, need_weights=True)
        self.assertEqual(logits.shape, (1, 3, 21))
        self.assertEqual(len(w["encoder"]), 2)
        self.assertEqual(w["decoder"][0][1].shape, (1, 4, 3, 3))
        token_loss(logits, torch.tensor([[2, 4, 20]])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        for layers in (m.encoder, m.decoder):
            self.assertFalse({p.data_ptr() for p in layers[0].parameters()} & {p.data_ptr() for p in layers[1].parameters()})
        self.assertIsNone(m.encode(src)[1])

    def test_checkpoint_independent_inference_and_no_oracles(self):
        m = self.model()
        s = {k: self.samples[0][k] for k in ("instruction", "initial_state")}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.pt"
            save_checkpoint(p, m, self.tokenizer, {"model": {"dropout": 0}}, 0)
            loaded, tokenizer, _ = load_checkpoint(p)
            with patch("dataset.expert_planner.plan", side_effect=AssertionError("oracle")), \
                 patch("dataset.referent_resolver.resolve_subtask", side_effect=AssertionError("oracle")), \
                 patch("dataset.language_generator.parse_instruction", side_effect=AssertionError("oracle"), create=True):
                self.assertEqual(predict(m, self.tokenizer, s, 8), predict(loaded, tokenizer, s, 8))
            for a, b in zip(m.parameters(), loaded.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_greedy_encodes_once_and_uses_no_labels(self):
        m = self.model()
        with patch.object(m, "encode", wraps=m.encode) as enc:
            actions = predict(m, self.tokenizer, {k: self.samples[0][k] for k in ("instruction", "initial_state")}, 5)
            self.assertEqual(enc.call_count, 1)
            self.assertLessEqual(len(actions), 5)
        with torch.no_grad():
            m.output.weight.zero_()
            m.output.bias.zero_()
            m.output.bias[20] = 100
        self.assertEqual(predict(m, self.tokenizer, self.samples[0]), [{"name": "EOS", "entity_id": None}])

    def test_physical_replay_stops_first_failure(self):
        attempted, illegal, _ = physical_replay(self.samples[0]["initial_state"],
            [{"name": "RELEASE", "entity_id": None}, {"name": "RETURN", "entity_id": None}])
        self.assertEqual((attempted, illegal), (1, 1))

    def test_no_forbidden_implementations_in_production(self):
        forbidden = ["nn.Transformer", "nn.MultiheadAttention", "scaled_dot_product_attention",
                     "from transformers", "import transformers"]
        for path in [*Path("models").glob("*.py"), *Path("learning").glob("*.py"), Path("train.py"), Path("evaluate.py")]:
            source = path.read_text(encoding="utf-8")
            for name in forbidden:
                self.assertNotIn(name, source)


if __name__ == "__main__":
    unittest.main()
