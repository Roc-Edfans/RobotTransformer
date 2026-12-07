"""Run the two frozen-split experiments in order, with checkpoint-based restart."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .dual_branch_report import ROOT, RUNS, read_json


def status(state, stage, **details):
    message = {'status': state, 'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details}
    temporary = ROOT / 'run_status.tmp'
    temporary.write_text(json.dumps(message, indent=2), encoding='utf-8')
    temporary.replace(ROOT / 'run_status.json')


def run(stage, command, stdout=None, stderr=None):
    status('running', stage, command=command)
    try:
        subprocess.run([sys.executable, '-B', *command], check=True, stdout=stdout, stderr=stderr)
    except subprocess.CalledProcessError as error:
        status('failed', stage, command=command, returncode=error.returncode)
        raise


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    test_log = ROOT / 'tests.txt'
    if not test_log.exists() or not test_log.read_text(encoding='utf-8').rstrip().endswith('OK'):
        with test_log.open('w', encoding='utf-8') as log:
            run('tests', ['-m', 'unittest', 'discover', '-s', 'tests', '-v'], log, subprocess.STDOUT)
    if not (ROOT / 'm4b_regression.json').exists():
        run('m4b_regression', ['-m', 'learning.dual_branch_report', '--verify-m4'])
    for variant in RUNS:
        output = Path('outputs') / variant
        for experiment in ('overfit', 'baseline'):
            summary = output / f'{experiment}_summary.json'
            if summary.exists():
                if experiment == 'overfit':
                    continue
                combined = output / 'training_summary.json'
                if combined.exists() and 'baseline' in read_json(combined):
                    continue
            command = ['train.py', '--config', f'configs/{variant}.yaml', '--experiment', experiment]
            if (output / f'{experiment}_last.pt').exists():
                command.append('--resume')
            run(f'{variant}_{experiment}', command, stdout=subprocess.DEVNULL)
        if not (output / 'metrics.json').exists():
            run(f'{variant}_evaluation', ['-m', 'learning.diagnosis', '--checkpoint',
                f'checkpoints/{variant}_best.pt', '--label', variant, '--output', str(output), '--warmup'])
        if not (output / 'attention_cases.json').exists():
            run(f'{variant}_attention', ['-m', 'learning.dual_branch_report', '--capture', variant])
    run('report', ['-m', 'learning.dual_branch_report'])
    status('completed', 'report')


if __name__ == '__main__':
    main()
