"""Run only missing 50-epoch cells, then shared train/validation diagnostics.

Usage: python -B -m learning.run_pointer_ablation
Completed runs are reused; interrupted runs resume saved optimizer/RNG state.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    root = Path('outputs/pointer_ablation')
    root.mkdir(parents=True, exist_ok=True)
    archived = root / 'run_status.json'
    if (root/'PAUSED').exists() or (archived.exists() and json.loads(archived.read_bytes()).get('status') == 'paused_by_user'):
        raise SystemExit('Ablation queue paused by user. Do not resume without a new explicit instruction.')


    def run(name, command):
        (root/'run_status.json').write_text(json.dumps({'stage': name, 'status': 'running',
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'command': command}, indent=2))
        with (root/f'{name}_console.txt').open('a', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-B', *command], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            (root/'run_status.json').write_text(json.dumps({'stage': name, 'status': 'failed', 'exit_code': result.returncode}))
            raise SystemExit(result.returncode)
        print(name, 'completed', flush=True)


    for name in ['m4a', 'm2_50']:
        output = Path('outputs')/name
        summary = output/'baseline_summary.json'
        if not summary.exists():
            command = ['train.py', '--config', f'configs/{name}.yaml', '--experiment', 'baseline']
            if (output/'baseline_last.pt').exists():
                command += ['--resume']
            run(name+'_training', command)
        if not (output/'metrics.json').exists():
            run(name+'_evaluation', ['-m', 'learning.diagnosis', '--checkpoint', f'checkpoints/{name}_best.pt',
                                     '--label', name, '--output', str(output)])

    for name in ['m2_50', 'm3_50']:
        output = root/(name+'_masked')
        if not (output/'metrics.json').exists():
            run(name+'_masked', ['-m', 'learning.diagnosis', '--checkpoint', f'checkpoints/{name}_best.pt',
                                '--label', name, '--output', str(output), '--existence-mask'])
    (root/'run_status.json').write_text(json.dumps({'status': 'completed', 'updated_utc': datetime.now(timezone.utc).isoformat()}))


if __name__ == '__main__':
    main()
