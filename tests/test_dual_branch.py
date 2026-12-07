import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from evaluate import load_checkpoint, predict
from learning.data import batch_logits, collate_fn, ActionDataset, load_splits, token_loss
from learning.tokenizer import Tokenizer
from models import build_model
from train import save_checkpoint


class DualBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        samples = load_splits(splits=['train'])['train']
        cls.tokenizer = Tokenizer.build(samples)
        cls.tokenizer.architecture = 'm5'
        def lengths(sample):
            features = cls.tokenizer.encode(sample)
            return sum(row[1] == 0 for row in features), sum(row[1] != 0 for row in features)
        cls.samples = sorted(samples[:40], key=lengths)[::39]
        cls.batch = collate_fn(list(ActionDataset(cls.samples, cls.tokenizer)))

    def model(self, variant):
        config = yaml.safe_load(Path(f'configs/{variant}.yaml').read_text())
        return build_model(self.tokenizer, config).eval(), config

    def test_masks_positions_parallel_qkv_and_pointer_mapping(self):
        for variant in ('m5a', 'm5b'):
            with self.subTest(variant=variant), torch.no_grad():
                model, _ = self.model(variant)
                lang_layer, entity_layer = model.language_encoder[0], model.entity_encoder[0]
                self.assertTrue(set(map(id, lang_layer.parameters())).isdisjoint(map(id, entity_layer.parameters())))
                b = self.batch
                source = b['src_ids']
                with patch.object(lang_layer, 'forward', wraps=lang_layer.forward) as lang, \
                        patch.object(entity_layer, 'forward', wraps=entity_layer.forward) as ent, \
                        patch.object(model.language_to_entity, 'forward', wraps=model.language_to_entity.forward) as cross:
                    ((memory, candidates, present), mask), weights = model.encode(source, b['src_padding_mask'], True)
                lang_inputs, lang_pad, _ = lang.call_args.args
                entity_inputs, entity_pad, _ = ent.call_args.args
                self.assertNotEqual(lang_pad.size(1), entity_pad.size(1))
                raw_embedded = model.embed_source(source)
                for i in range(source.size(0)):
                    valid = ~b['src_padding_mask'][i]
                    kinds = source[i, :, 1]
                    torch.testing.assert_close(lang_inputs[i, ~lang_pad[i]], raw_embedded[i, valid & kinds.eq(0)])
                    torch.testing.assert_close(entity_inputs[i, ~entity_pad[i]], raw_embedded[i, valid & kinds.ne(0)])
                pre_lang, pre_entity, values = cross.call_args.args
                self.assertIs(pre_entity, values)
                torch.testing.assert_close(pre_lang, lang_layer(lang_inputs, lang_pad)[0])
                torch.testing.assert_close(pre_entity, entity_layer(entity_inputs, entity_pad)[0])
                torch.testing.assert_close(mask, torch.cat((lang_pad, entity_pad), dim=1))
                self.assertEqual(memory.shape, (*mask.shape, 64))
                self.assertTrue(memory[mask].eq(0).all())
                lang_cross = weights['language_to_entity']
                self.assertEqual(lang_cross.shape, (2, 4, lang_pad.size(1), entity_pad.size(1)))
                self.assertTrue(lang_cross.masked_select(entity_pad[:, None, None]).eq(0).all())
                self.assertTrue(lang_cross.masked_select(lang_pad[:, None, :, None]).eq(0).all())
                if variant == 'm5b':
                    with patch.object(model.entity_to_language, 'forward', wraps=model.entity_to_language.forward) as reverse:
                        model.encode(source, b['src_padding_mask'], True)
                    query, key, value = reverse.call_args.args
                    self.assertIs(key, value)
                    torch.testing.assert_close(query, pre_entity)
                    torch.testing.assert_close(key, pre_lang)
                    torch.testing.assert_close(reverse.call_args.kwargs['key_padding_mask'], lang_pad)
                    self.assertTrue(weights['entity_to_language'].masked_select(lang_pad[:, None, None]).eq(0).all())
                else:
                    self.assertIsNone(weights['entity_to_language'])
                    torch.testing.assert_close(memory[:, lang_pad.size(1):][~entity_pad], pre_entity[~entity_pad])
                for i in range(source.size(0)):
                    entity_rows = source[i][source[i, :, 1].ne(0)]
                    kinds = entity_rows[:, 1]
                    expected = set(entity_rows[kinds.eq(3) | kinds.eq(4), 2].int().tolist())
                    self.assertEqual(set(torch.where(present[i])[0].add(1).tolist()), expected)
                    for row, feature in zip(entity_rows, memory[i, lang_pad.size(1):]):
                        if row[1] in (3, 4):
                            torch.testing.assert_close(candidates[i, int(row[2]) - 1], feature)
                with patch.object(model.decoder[0].cross_attention, 'forward',
                                  wraps=model.decoder[0].cross_attention.forward) as decoder_cross:
                    model.decode(b['decoder_input_ids'], ((memory, candidates, present), mask))
                self.assertIs(decoder_cross.call_args.args[1], memory)
                self.assertIs(decoder_cross.call_args.kwargs['key_padding_mask'], mask)

    def test_batch_padding_and_backward(self):
        for variant in ('m5a', 'm5b'):
            with self.subTest(variant=variant):
                model, _ = self.model(variant)
                logits = batch_logits(model, self.batch)
                self.assertFalse(torch.isnan(logits).any() or torch.isposinf(logits).any())
                for i, example in enumerate(ActionDataset(self.samples, self.tokenizer)):
                    single = batch_logits(model, collate_fn([example]))
                    torch.testing.assert_close(logits[i, :single.size(1)], single[0], atol=1e-6, rtol=1e-5)
                _, details = model(self.batch['src_ids'], self.batch['decoder_input_ids'],
                                   self.batch['src_padding_mask'], need_weights=True)
                pointer = details['decoder']['pointer']
                self.assertTrue(pointer['move_log_probs'].masked_select(~pointer['present'][:, None]).isneginf().all())
                loss = token_loss(logits, self.batch['target_ids'], log_probs=True)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_checkpoint_greedy_and_input_isolation(self):
        for variant in ('m5a', 'm5b'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temporary:
                model, config = self.model(variant)
                path = Path(temporary) / 'best.pt'
                save_checkpoint(path, model, self.tokenizer, config, 1)
                loaded, tokenizer, checkpoint = load_checkpoint(path)
                self.assertEqual(checkpoint['config'], config)
                sample = self.samples[0]
                static = {key: sample[key] for key in ('instruction', 'initial_state')}
                with patch.object(loaded, 'encode', wraps=loaded.encode) as encode:
                    actions = predict(loaded, tokenizer, static, max_steps=5)
                    self.assertEqual(encode.call_count, 1)
                self.assertEqual(actions, predict(model, self.tokenizer, sample, max_steps=5))
                mutated = dict(static, actions=[], task=None, pre_action_states=[], final_state=None)
                self.assertEqual(tokenizer.encode(mutated), tokenizer.encode(static))
                b = self.batch
                with torch.no_grad():
                    original = batch_logits(model, b)
                    changed = b['decoder_input_ids'].clone()
                    changed[:, 2:] = 2
                    other = model(b['src_ids'], changed, b['src_padding_mask'])
                    torch.testing.assert_close(original[:, :2], other[:, :2])
