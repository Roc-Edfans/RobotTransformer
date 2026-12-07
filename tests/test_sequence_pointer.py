import unittest
import torch
from learning.tokenizer import Tokenizer, state_tokens
from learning.data import load_splits, make_loader
from models import build_model
from models.entity_encoder import entity_index
import test_pointer


class SequencePointerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.samples = load_splits(splits=['train', 'validation'])
        cls.all_samples = cls.samples['train'] + cls.samples['validation']
        cls.samples = cls.samples['train']
        cls.tok = Tokenizer.build(cls.samples)
        cls.tok.architecture = 'm4a'
        cls.config = {'architecture': 'm4a', 'model': {'dropout': 0.}}

    def test_exact_m2_stream_and_definition_positions_all_samples(self):
        original = Tokenizer(self.tok.tokens)
        for sample in self.all_samples:
            rows = self.tok.encode(sample)
            self.assertEqual([r[0] for r in rows], original.encode(sample))
            state, positions = state_tokens(sample['initial_state'], True)
            entities = sample['initial_state']['objects'] + sample['initial_state']['containers']
            self.assertEqual(set(positions), {e['id'] for e in entities})
            self.assertEqual(sorted(r[1] for r in rows if r[1]), sorted(entity_index(e['id']) for e in entities))
            for entity, pos in positions.items():
                self.assertEqual(state[pos], entity)
                self.assertEqual(state[pos-1], entity.split('_')[0])

    def test_repeated_relation_ids_do_not_select_references(self):
        import copy
        state = copy.deepcopy(self.samples[0]['initial_state'])
        obj, box = state['objects'][0], state['containers'][0]
        state['robot']['holding'] = obj['id']
        state['interaction_target'] = box['id']
        obj['container_id'] = box['id']
        box['object_ids'] = [obj['id']]
        tokens, positions = state_tokens(state, True)
        self.assertGreater(tokens.count(obj['id']), 2)
        self.assertGreater(tokens.count(box['id']), 2)
        self.assertNotEqual(positions[obj['id']], tokens.index(obj['id']))
        self.assertEqual(tokens[positions[obj['id']]-1], 'object')
        self.assertEqual(tokens[positions[box['id']]-1], 'container')

    def test_contextual_gather_and_padding(self):
        batch = next(iter(make_loader(self.samples[:8], self.tok, 8)))
        model = build_model(self.tok, self.config).eval()
        (encoded, entities, present), _ = model.encode(batch['src_ids'], batch['src_padding_mask'])
        for b, rows in enumerate(batch['src_ids']):
            for pos, row in enumerate(rows):
                if row[1]:
                    torch.testing.assert_close(entities[b, row[1]-1], encoded[b, pos])
            self.assertEqual(present[b].sum(), rows[:, 1].ne(0).sum())
        logits = model(batch['src_ids'], batch['decoder_input_ids'], batch['src_padding_mask'], batch['target_padding_mask'])
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones(logits.shape[:2]))

    test_checkpoint_backward_inference = test_pointer.PointerTests.test_training_checkpoint_and_action_interface

    def test_fixed_classifier_support_control(self):
        from learning.existence_mask import apply_existence_mask
        for arch in ['m2', 'm3']:
            tok = Tokenizer(self.tok.tokens, arch)
            model = build_model(tok, {'architecture': arch, 'model': {'dropout': 0.}}).eval()
            original = next(iter(make_loader(self.samples[:3], tok, 3)))
            before = model(original['src_ids'], original['decoder_input_ids'], original['src_padding_mask'], original['target_padding_mask'])
            tok = apply_existence_mask(model, tok)
            batch = next(iter(make_loader(self.samples[:3], tok, 3)))
            after = model(batch['src_ids'], batch['decoder_input_ids'], batch['src_padding_mask'], batch['target_padding_mask'])
            valid = torch.isfinite(after)
            torch.testing.assert_close(before[valid], after[valid])
            for b, sample in enumerate(self.samples[:3]):
                present = {entity_index(e['id']) for e in sample['initial_state']['objects']+sample['initial_state']['containers']}
                for slot in range(1,11):
                    self.assertEqual(bool(valid[b,0,slot+1]), slot in present)
