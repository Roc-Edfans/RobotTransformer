"""整理核验入口。记录已有权重的加载结果及固定样本推理指纹。"""
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from dataset.task import Task
from dataset.task_evaluator import evaluate as evaluate_task
from evaluate import load_checkpoint, physical_replay, predict
from learning.data import load_splits
from learning.physics_constraint import rollout
from learning.tokenizer import Tokenizer
from models import build_model


def tensor_signature(tensor):
    values = tensor.detach().cpu().contiguous()
    return {'shape': list(values.shape), 'dtype': str(values.dtype),
            'sha256': hashlib.sha256(values.numpy().tobytes()).hexdigest()}


def load_recovery(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    config = payload['config']
    tokens = json.loads((path.parent / 'vocabulary.json').read_bytes())['tokens']
    tokenizer = Tokenizer(tokens, config.get('architecture', 'm2'))
    model = build_model(tokenizer, config)
    model.load_state_dict(payload['model'], strict=True)
    return model.eval(), tokenizer, payload


def load_all():
    inventory = {}
    saved = sorted(Path('checkpoints').glob('*.pt')) + sorted(Path('outputs').rglob('*.pt'))
    for path in saved:
        if path.name == 'baseline_last.pt':
            model, _, checkpoint = load_recovery(path)
        else:
            model, _, checkpoint = load_checkpoint(path)
        inventory[path.as_posix()] = {'epoch': checkpoint['epoch'],
                                      'parameters': sum(p.numel() for p in model.parameters()),
                                      'names_and_shapes': {name: list(p.shape) for name, p in model.named_parameters()}}
    return inventory


def prediction_signature(model, tokenizer, sample, constrained):
    scores = []
    original_decode = model.decode

    def capture(*args, **kwargs):
        logits, details = original_decode(*args, **kwargs)
        scores.append(tensor_signature(logits))
        return logits, details

    with patch.object(model, 'decode', capture):
        if constrained:
            result = rollout(model, tokenizer, sample['instruction'], sample['initial_state'], constrained=True)
            actions = result.actions
        else:
            result = None
            actions = predict(model, tokenizer, sample)
    semantic = evaluate_task(sample['initial_state'], Task.from_dict(sample['task']), actions)
    attempted, illegal, trace = physical_replay(sample['initial_state'], actions, keep_trace=True)
    return {'decoder_logits': scores, 'actions': actions, 'execution': {'attempted': attempted, 'illegal': illegal,
            'trace': trace, 'semantic': asdict(semantic)}, 'physical_constraint': asdict(result) if result else None}


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sample_ids = ('validation_00017', 'validation_00028', 'validation_00109')
    frozen = load_splits('data', ['validation'])['validation']
    selected = {s['sample_id']: s for s in frozen if s['sample_id'] in sample_ids}
    assert set(selected) == set(sample_ids)
    variants = {
        'm2': ('checkpoints/m2_50_best.pt', False),
        'm4b': ('checkpoints/m4_best.pt', False),
        'm5b': ('checkpoints/m5b_5000_best.pt', False),
        'm6_epoch10': ('outputs/m6/baseline_last.pt', False),
        'm6_epoch0': ('checkpoints/m6_best.pt', False),
        'm7': ('checkpoints/m5b_5000_best.pt', True),
    }
    checks = {}
    for label, (path, constrained) in variants.items():
        loader = load_recovery if path.endswith('baseline_last.pt') else load_checkpoint
        model, tokenizer, checkpoint = loader(Path(path))
        checks[label] = {'checkpoint': path, 'epoch': checkpoint['epoch'], 'samples': {
            sample_id: prediction_signature(model, tokenizer, selected[sample_id], constrained) for sample_id in sample_ids}}
    return {'weights': load_all(), 'inference': checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    raw = json.dumps(run(), ensure_ascii=False, indent=2).encode('utf-8')
    snapshot = json.loads(raw)
    runs = sum(len(v['samples']) for v in snapshot['inference'].values())
    if args.compare:
        before = args.compare.read_bytes()
        if args.compare.suffix == '.gz':
            before = gzip.decompress(before)
        previous = json.loads(before)
        if snapshot != previous:
            raise SystemExit('整理前后的权重加载、logits、动作或执行结果存在差异。')
        previous_raw = json.dumps(previous, ensure_ascii=False, indent=2).encode('utf-8')
        proof = {'baseline': args.compare.as_posix(), 'matched': True,
                 'before_snapshot_sha256': hashlib.sha256(previous_raw).hexdigest(),
                 'current_snapshot_sha256': hashlib.sha256(raw).hexdigest(),
                 'checkpoint_loads': len(snapshot['weights']), 'inference_runs': runs,
                 'modes': {name: list(case['samples']) for name, case in snapshot['inference'].items()}}
        raw = (json.dumps(proof, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    args.output.write_bytes(gzip.compress(raw, mtime=0) if args.output.suffix == '.gz' else raw)
    print(f"Loaded {len(snapshot['weights'])} checkpoints; verified {runs} inference runs.")


if __name__ == '__main__':
    main()
