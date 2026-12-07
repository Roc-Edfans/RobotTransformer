"""Predict a bundled observation with a checkpoint trained by the user."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from evaluate import load_checkpoint
from learning.physics_constraint import rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='outputs/quickstart/best.pt')
    parser.add_argument('--sample', default='examples/data/validation.jsonl')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=32)
    parser.add_argument('--constrained', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, tokenizer, _ = load_checkpoint(args.checkpoint)
    sample = json.loads(Path(args.sample).read_text(encoding='utf-8').splitlines()[args.index])
    result = rollout(model, tokenizer, sample['instruction'], sample['initial_state'],
                     args.max_steps, constrained=args.constrained)
    print(json.dumps({'instruction': sample['instruction'], 'actions': result.actions,
                      'termination': result.termination, 'execution_reason': result.execution_reason},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
