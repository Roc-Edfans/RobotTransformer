"""Preflight, train or resume the single M6 run, and evaluate its selected weight."""
import argparse
from pathlib import Path
import subprocess
import sys

import yaml

from .run_data_scaling import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/m6.yaml')
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_bytes())
    if config['architecture'] != 'm6' or config['output_dir'] != 'outputs/m6' or config['checkpoint'] != 'checkpoints/m6_best.pt':
        raise ValueError('This runner only operates on the M6 experiment')
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'run_status.json'

    def stage(name, command, **kwargs):
        write_json(status_path, {'status': 'running', 'stage': name, 'command': command})
        try:
            subprocess.run([sys.executable, '-B', *command], check=True, **kwargs)
        except subprocess.CalledProcessError as error:
            write_json(status_path, {'status': 'failed', 'stage': name, 'returncode': error.returncode})
            raise
        except KeyboardInterrupt:
            write_json(status_path, {'status': 'interrupted', 'stage': name})
            raise

    test_log = output / 'preflight_tests.txt'
    if not test_log.exists() or not test_log.read_text(encoding='utf-8').rstrip().endswith('OK'):
        with test_log.open('w', encoding='utf-8') as log:
            stage('preflight', ['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_dynamic_feedback.py', '-v'],
                  stdout=log, stderr=subprocess.STDOUT)
    if not (output / 'training_summary.json').is_file():
        command = ['train.py', '--config', args.config, '--experiment', 'baseline']
        if (output / 'baseline_last.pt').is_file():
            command.append('--resume')
        stage('fine_tuning', command, stdout=subprocess.DEVNULL)
    if not (output / 'metrics.json').is_file():
        stage('evaluation', ['-m', 'learning.dynamic_feedback_results', '--evaluate'])
    stage('report', ['-m', 'learning.dynamic_feedback_results'])
    write_json(status_path, {'status': 'complete', 'stage': 'report'})


if __name__ == '__main__':
    main()
