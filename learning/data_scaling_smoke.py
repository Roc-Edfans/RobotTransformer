"""Validate expanded inputs and compare interrupted and uninterrupted mini runs."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from evaluate import load_checkpoint, predict
from learning.data import experiment_tokenizer, load_splits
from learning.run_data_scaling import OUTPUT, load_plan, read_json, write_json
import train


def resume_check(samples, validation, tokenizer, config, directory):
    expected = None
    for interrupted in (False, True):
        output = directory / ('resumed' if interrupted else 'continuous')
        output.mkdir(parents=True)
        options = dict(config, max_epochs=2, min_epochs=3, validation_interval=1, batch_size=4,
                       max_decode_steps=8, checkpoint=str(output / 'best.pt'))
        settings = ('baseline', samples, validation, tokenizer, options, output)
        if interrupted:
            train_epoch = train.train_epoch
            calls = 0

            def interrupt(*args):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InterruptedError('intentional smoke-test interruption')
                return train_epoch(*args)

            with patch.object(train, 'train_epoch', interrupt):
                try:
                    train.run_experiment(*settings)
                except InterruptedError:
                    pass
                else:
                    raise AssertionError('Smoke test did not interrupt')
            report = train.run_experiment(*settings, resume=True)
        else:
            report = train.run_experiment(*settings)
        model, loaded, _ = load_checkpoint(options['checkpoint'])
        assert loaded.tokens == tokenizer.tokens and predict(model, loaded, validation[0], max_steps=8)
        last = torch.load(output / 'baseline_last.pt', weights_only=True, map_location='cpu')
        assert report['optimizer_steps'] == 6 and last['history'][-1]['optimizer_steps'] == 6
        assert all(torch.isfinite(weight).all() for weight in last['model'].values())
        if expected is not None:
            for key in expected['model']:
                torch.testing.assert_close(last['model'][key], expected['model'][key], atol=0, rtol=0)
            assert torch.equal(last['torch_rng'], expected['torch_rng'])
            assert torch.equal(last['loader_rng'], expected['loader_rng'])
        expected = last


def verify_checkpoints(runs, include_expanded=False):
    identities = {key: (Path('outputs') / key, Path('checkpoints') / f'{key}_best.pt', True)
                  for key in ('m2_50', 'm5b')}
    if include_expanded:
        identities.update({key: (Path(config['output_dir']), Path(config['checkpoint']), False)
                           for key, (_, config) in runs.items() if (Path(config['output_dir']) / 'training_summary.json').exists()})
    result = {}
    for key, (output, best_path, historical) in identities.items():
        path = output / 'baseline_last.pt'
        state = torch.load(path, weights_only=True, map_location='cpu')
        updates = {int(parameter['step'].item()) for parameter in state['optimizer']['state'].values()}
        model, tokenizer, selected = load_checkpoint(best_path)
        training = read_json(output / 'training_summary.json')['baseline']
        expected = 3150 if historical else training['optimizer_steps']
        if state['epoch'] != training['epochs'] or updates != {expected} or selected['epoch'] != training['best_epoch']:
            raise ValueError(f'Checkpoint does not match the training record: {key}')
        if state.get('best_weights') is not None:
            for name, weights in model.state_dict().items():
                torch.testing.assert_close(weights, state['best_weights'][name], rtol=0, atol=0)
        if tokenizer.tokens != read_json(output / 'vocabulary.json')['tokens']:
            raise ValueError(f'Checkpoint does not match the vocabulary record: {key}')
        result[key] = {'optimizer_updates': expected, 'epochs': state['epoch'], 'checkpoint_epoch': selected['epoch'],
                       'vocabulary_sha256': hashlib.sha256(json.dumps(tokenizer.tokens).encode()).hexdigest(),
                       'source': path.as_posix(), 'verified_from_adamw_state': True}
    if len({row['vocabulary_sha256'] for row in result.values()}) != 1:
        raise ValueError('Checkpoint input vocabulary changed across training sizes')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data_scaling.yaml')
    parser.add_argument('--check-artifacts', action='store_true')
    args = parser.parse_args()
    _, runs = load_plan(args.config)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    checked_path = 'checkpoint_verification.json' if args.check_artifacts else 'historical_optimizer_updates.json'
    write_json(OUTPUT / checked_path, verify_checkpoints(runs, args.check_artifacts))
    if args.check_artifacts:
        return
    result = {}
    for label, (_, config) in runs.items():
        split = load_splits(config['data_dir'], config['splits'], config['train_file'])
        train_rows, valid_rows = split['train'], split['validation']
        assert len(train_rows) == int(label.rsplit('_', 1)[1]) and len(valid_rows) == 300
        tokenizer, check = experiment_tokenizer(train_rows, config)
        # Include both historical and newly generated rows, with an incomplete final batch.
        sample = train_rows[:3] + train_rows[1998:2002] + train_rows[-2:]
        stripped = {k: sample[-1][k] for k in ('instruction', 'initial_state')}
        assert tokenizer.encode(stripped) == tokenizer.encode(sample[-1])
        with TemporaryDirectory(prefix='scaling_smoke_', dir=OUTPUT) as temporary:
            resume_check(sample, valid_rows[:4], tokenizer, config, Path(temporary))
        result[label] = {'train': len(train_rows), 'validation': len(valid_rows), 'input_whitelist': True,
                         'optimizer_steps_per_smoke_run': 6, 'exact_resume': True, 'vocabulary': check}
    write_json(OUTPUT / 'smoke.json', result)


if __name__ == '__main__':
    main()
