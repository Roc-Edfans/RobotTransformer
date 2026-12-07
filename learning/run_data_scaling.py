"""Run the fixed data-scaling matrix once, resuming each committed stage."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import yaml

OUTPUT = Path('outputs/data_scaling')


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def status(state, stage, **details):
    write_json(OUTPUT / 'run_status.json', {'status': state, 'stage': stage,
               'updated_utc': datetime.now(timezone.utc).isoformat(), **details})


def run(stage, command, stdout=None, stderr=None):
    status('running', stage, command=command)
    try:
        subprocess.run([sys.executable, '-B', *command], check=True, stdout=stdout, stderr=stderr)
    except subprocess.CalledProcessError as error:
        status('failed', stage, command=command, returncode=error.returncode)
        raise
    except KeyboardInterrupt:
        status('interrupted', stage, command=command)
        raise


def load_plan(path):
    plan = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    runs = {}
    for entry in plan['runs']:
        model, size = entry['model'], entry['samples']
        key = f'{model}_{size}'
        config_path = Path('configs') / f'{key}.yaml'
        config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        baseline = yaml.safe_load(Path(plan['models'][model]).read_text(encoding='utf-8'))
        stable = ('architecture', 'model', 'seed', 'device', 'cpu_threads', 'interop_threads', 'batch_size',
                  'learning_rate', 'weight_decay', 'gradient_clip', 'max_epochs', 'validation_interval', 'max_decode_steps')
        if any(config[field] != baseline[field] for field in stable) or config.get('scheduler'):
            raise ValueError(f'Unexpected model or optimizer setting: {key}')
        expected = {'output_dir': f'outputs/{key}', 'checkpoint': f'checkpoints/{key}_best.pt',
                    'train_file': f"{plan['expanded_dir']}/train_{size}.jsonl", 'splits': ['train', 'validation'],
                    'vocabulary_reference': f"{baseline['output_dir']}/vocabulary.json"}
        if any(config[field] != value for field, value in expected.items()) or config['min_epochs'] <= config['max_epochs']:
            raise ValueError(f'Unexpected run destinations, vocabulary, splits, or early stopping: {key}')
        runs[key] = (config_path, config)
    if list(runs) != ['m5b_5000'] or [block['count'] for block in plan['blocks']] != [3000]:
        raise ValueError('The active Stage 5 plan covers M5-B D5000 only')
    return plan, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data_scaling.yaml')
    args = parser.parse_args()
    plan, runs = load_plan(args.config)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = Path(plan['expanded_dir']) / 'manifest.json'
    if not manifest.exists():
        with (OUTPUT / 'generation.log').open('a', encoding='utf-8') as log:
            run('generation', ['-m', 'dataset.expand_training', '--config', args.config], log, subprocess.STDOUT)
    smoke = OUTPUT / 'smoke.json'
    if not smoke.exists() or not (OUTPUT / 'historical_optimizer_updates.json').exists():
        run('expanded_data_smoke', ['-m', 'learning.data_scaling_smoke', '--config', args.config])
    tests = OUTPUT / 'tests.txt'
    if not tests.exists() or not tests.read_text(encoding='utf-8').rstrip().endswith('OK'):
        with tests.open('w', encoding='utf-8') as log:
            run('tests', ['-m', 'unittest', 'discover', '-s', 'tests', '-v'], log, subprocess.STDOUT)
    for label, (config_path, config) in runs.items():
        output = Path(config['output_dir'])
        summary = output / 'training_summary.json'
        if not summary.exists() or 'baseline' not in read_json(summary):
            command = ['train.py', '--config', str(config_path), '--experiment', 'baseline']
            if (output / 'baseline_last.pt').exists():
                command.append('--resume')
            run(f'{label}_training', command, stdout=subprocess.DEVNULL)
        if not (output / 'metrics.json').exists():
            run(f'{label}_evaluation', ['-m', 'learning.diagnosis', '--checkpoint', config['checkpoint'],
                '--label', label, '--output', str(output), '--warmup'])
        run(f'{label}_summary', ['-m', 'learning.data_scaling_report', '--config', args.config, '--no-plots'])
    run('verify_checkpoints', ['-m', 'learning.data_scaling_smoke', '--config', args.config, '--check-artifacts'])
    run('report', ['-m', 'learning.data_scaling_report', '--config', args.config])
    status('completed', 'revised_stage_5', active_training=False, completed_runs=list(runs))


if __name__ == '__main__':
    main()
