import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import yaml

from dataset.state_codec import observation, restore_state, state_before_action
from environment import Action, execute
from evaluate import load_checkpoint
from learning.data import batch_logits, experiment_tokenizer, load_splits, token_loss
from learning.feedback import FeedbackDataset, feedback_collate, feedback_loader, paired_source, rollout
from learning.tokenizer import ACTION_TO_ID, action_ids
from models import build_model
import train


class DynamicFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.config = yaml.safe_load(Path('configs/m6.yaml').read_bytes())
        splits = load_splits('data', ['train', 'validation'], cls.config['train_file'])
        assert len(splits['train']) == 5000 and len(splits['validation']) == 300
        cls.validation = splits['validation']
        cls.tokenizer, _ = experiment_tokenizer(splits['train'], cls.config)
        cls.sample = next(s for s in cls.validation if any(a['name'] == 'RELEASE' for a in s['actions']))

    def initialized(self):
        model = build_model(self.tokenizer, self.config)
        self.assertEqual(train.initialize_feedback(model, self.tokenizer, self.config), 42)
        return model

    def test_baseline_equivalence_all_validation_positions(self):
        model = self.initialized().eval()
        static, _, _ = load_checkpoint(self.config['initial_checkpoint'])
        total = first = 0
        self.assertEqual(torch.count_nonzero(model.state_delta.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(model.state_delta.bias).item(), 0)
        with torch.no_grad():
            for batch in feedback_loader(self.validation, self.tokenizer, 32, training=False, seed=42):
                logits = batch_logits(model, batch)
                original = batch_logits(static, {**batch, 'src_ids': batch['src_ids'][..., :23].contiguous()})
                torch.testing.assert_close(logits, original, rtol=0, atol=0)
                total += batch['target_ids'].ne(0).sum().item()
                first += batch['target_ids'][:, 0].ne(0).sum().item()
        self.assertEqual(total, sum(len(s['actions']) for s in self.validation))
        self.assertEqual(first, 300)
        print(f'Exact M5-B logits on {first} first moves and {total} total supervised validation positions', flush=True)

    def test_alignment_and_pre_action_indices(self):
        env = restore_state(self.sample['initial_state'])
        original = self.tokenizer.encode(self.sample)
        release_seen = False
        for index, action in enumerate(self.sample['actions']):
            current = state_before_action(self.sample, index)
            self.assertEqual(observation(env), current)
            shuffled = {**current, **{key: current[key][::-1] for key in ('objects', 'containers', 'obstacles')}}
            torch.testing.assert_close(paired_source(original, shuffled, self.tokenizer.token_to_id),
                                       paired_source(original, current, self.tokenizer.token_to_id))
            result = execute(env, Action(**action))
            self.assertTrue(result.success)
            if action['name'] == 'RELEASE':
                release_seen = True
                following = state_before_action(self.sample, index + 1)
                self.assertIsNone(following['robot']['holding'])
                self.assertEqual(following, observation(env))
                changed = paired_source(original, following, self.tokenizer.token_to_id)
                self.assertTrue(changed[:, :23].ne(changed[:, 23:]).any())
                self.assertNotEqual(current['containers'], following['containers'])
                self.assertNotEqual(current['objects'], following['objects'])
        self.assertTrue(release_seen)

    def test_masking_no_future_supervision_and_gradients(self):
        altered = copy.deepcopy(self.sample)
        altered['actions'][3:] = [{'name': 'EOS', 'entity_id': None}] * (len(altered['actions']) - 3)
        altered['action_states'][3:] = [None] * (len(altered['action_states']) - 3)
        dataset = FeedbackDataset([self.sample, altered], self.tokenizer, True, 42)
        size = len(self.sample['actions'])
        for left, right in zip(dataset[2], dataset[size+2]):
            torch.testing.assert_close(left, right)
        batch = feedback_collate([dataset[0], dataset[2]])
        self.assertEqual(batch['target_ids'].ne(0).sum(dim=-1).tolist(), [1, 1])
        self.assertEqual(batch['decoder_input_ids'][1].tolist(), [ACTION_TO_ID['BOS'], *action_ids(self.sample['actions'][:2])])
        self.assertTrue(batch['target_padding_mask'][0, -1])
        model = self.initialized().eval()
        logits = batch_logits(model, batch)
        changed = batch['decoder_input_ids'].clone()
        changed[1, 2] = ACTION_TO_ID['EOS']
        torch.testing.assert_close(logits[1, :2], batch_logits(model, {**batch, 'decoder_input_ids': changed})[1, :2])
        loss = token_loss(logits, batch['target_ids'], log_probs=True)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertGreater(model.state_delta.weight.grad.abs().sum().item(), 0)

    def test_rollout_observes_execution_and_static_control(self):
        planned = action_ids(self.sample['actions'])
        model = self.initialized().eval()
        initial = self.tokenizer.encode(self.sample)
        sources = []

        def encode(source, mask):
            sources.append(source.clone())
            return object(), None

        def decode(prefix, memory):
            logits = torch.zeros((1, prefix.size(1), len(ACTION_TO_ID)))
            logits[0, -1, planned[prefix.size(1)-1]] = 1
            return logits, None

        with patch.object(model, 'encode', encode), patch.object(model, 'decode', decode):
            trace = []
            actions = rollout(model, self.tokenizer, self.sample['instruction'], self.sample['initial_state'], trace=trace)
            self.assertEqual(actions, self.sample['actions'])
            self.assertTrue(all(row['success'] for row in trace))
            for index, source in enumerate(sources):
                expected = paired_source(initial, state_before_action(self.sample, index), self.tokenizer.token_to_id)
                torch.testing.assert_close(source[0], expected)
            sources.clear()
            static_trace = []
            self.assertEqual(rollout(model, self.tokenizer, self.sample['instruction'], self.sample['initial_state'],
                                     feedback=False, trace=static_trace), actions)
            self.assertEqual(static_trace, trace)
            self.assertEqual(len(sources), 1)
            planned[0] = ACTION_TO_ID['RELEASE']
            failure_trace = []
            rollout(model, self.tokenizer, self.sample['instruction'], self.sample['initial_state'], trace=failure_trace)
            self.assertEqual(len(failure_trace), 1)
            self.assertFalse(failure_trace[0]['success'])

    def test_epoch_position_coverage_and_exact_resume(self):
        rows = self.validation[:4]
        dataset = FeedbackDataset(rows, self.tokenizer, False, 42)
        seen = set()
        for epoch in range(1, 1 + max(len(row['actions']) for row in rows)):
            summary = dataset.select_epoch(epoch)
            self.assertEqual(sum(summary['by_action'].values()), len(rows))
            seen.update(dataset.positions)
        self.assertEqual(len(seen), sum(len(row['actions']) for row in rows))
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('full', 'resumed'):
                output = root / name
                output.mkdir()
                options = dict(self.config, max_epochs=2, validation_interval=1, batch_size=2,
                               output_dir=str(output), checkpoint=str(output / 'best.pt'))
                if name == 'full':
                    train.run_experiment('baseline', rows, rows, self.tokenizer, options, output)
                    continue
                original_train_epoch = train.train_epoch
                calls = 0

                def interrupted(*args):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise InterruptedError('test interruption')
                    return original_train_epoch(*args)

                with patch.object(train, 'train_epoch', interrupted), self.assertRaises(InterruptedError):
                    train.run_experiment('baseline', rows, rows, self.tokenizer, options, output)
                train.run_experiment('baseline', rows, rows, self.tokenizer, options, output, resume=True)
            full, resumed = [torch.load(root / name / 'baseline_last.pt', weights_only=True) for name in ('full', 'resumed')]
            self.assertEqual(full['history'][-1]['sampling'], resumed['history'][-1]['sampling'])
            self.assertEqual(full['best_epoch'], resumed['best_epoch'])
            for key in full['model']:
                torch.testing.assert_close(full['model'][key], resumed['model'][key], rtol=0, atol=0)
            self.assertTrue(torch.equal(full['torch_rng'], resumed['torch_rng']))
            self.assertTrue(torch.equal(full['loader_rng'], resumed['loader_rng']))
