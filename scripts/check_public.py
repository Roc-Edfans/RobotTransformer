"""Run checks that require no private/local datasets or trained checkpoints.

Run from repository root: python -B scripts/check_public.py
"""
from pathlib import Path
import ast
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

if __name__ == '__main__':
    if Path.cwd().resolve() != ROOT:
        raise SystemExit('Run this command from the repository root.')
    for directory in ('environment', 'dataset', 'models', 'learning', 'tests', 'scripts'):
        for path in (ROOT / directory).glob('*.py'):
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    import torch
    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        'test_environment', 'test_diagnosis', 'test_physics_constraint',
        'test_transformer.AttentionTests', 'test_dataset.DatasetTests',
    ])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
