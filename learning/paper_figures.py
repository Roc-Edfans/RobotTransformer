"""Reproduce paper figures 4/5 from frozen checkpoints and historical logs.

Run from repository root: python -B -m learning.paper_figures
"""
import csv
import hashlib
import json
import math
import re
import os
import sys
from pathlib import Path

# Match the existing reporting runtime: sequential MKL avoids a second OpenMP.
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
_dll_handle = None
if os.name == 'nt':
    dll_dir = Path(sys.prefix) / 'Library' / 'bin'
    if dll_dir.exists():
        _dll_handle = os.add_dll_directory(str(dll_dir))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import load_checkpoint
from learning.data import source_padding_mask
from learning.dual_branch_report import entity_labels
from learning.tokenizer import ACTION_TO_ID, ids_to_actions

OUT = Path('figures')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight')
    fig.savefig(OUT / (name + '.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)


@torch.inference_mode()
def attention():
    samples = [json.loads(line) for line in Path('data/validation.jsonl').read_text(encoding='utf-8').splitlines()]
    candidates = [s for s in samples if re.search(r'(red|blue|green|yellow) (cube|sphere|cylinder)', s['instruction'].lower())]
    # Select by linguistic criteria alone, before looking at either prediction.
    sample = min(candidates, key=lambda s: (len(s['instruction']), s['sample_id']))
    records, arrays = {}, {}
    for variant in ('m5a', 'm5b'):
        path = f'checkpoints/{variant}_best.pt'
        model, tokenizer, ck = load_checkpoint(path)
        rows = tokenizer.encode(sample)
        src = torch.tensor([rows], dtype=torch.float32)
        mask = source_padding_mask(src)
        greedy = model.greedy_decode(src, mask, ck['config']['max_decode_steps'])
        prefix = torch.cat((greedy.new_tensor([[ACTION_TO_ID['BOS']]]), greedy[:, :-1]), dim=1)
        scores, details = model(src, prefix, mask, need_weights=True)
        assert torch.equal(scores.argmax(-1), greedy)
        tokens = tokenizer.decode(row[0] for row in rows if row[1] == 0)
        erows = [row for row in rows if row[1] != 0]
        labels, _ = entity_labels(erows, sample['initial_state'])
        ti = [i for i, token in enumerate(tokens) if token.lower() not in {'src_bos', 'src_eos', 'sep', '.', ','}]
        ei = [i for i, row in enumerate(erows) if int(row[1]) in (3, 4)]
        short = [re.sub(r' \([^)]*\)', '', labels[i]) for i in ei]
        record = {'checkpoint': path, 'sha256': sha(path), 'epoch': ck['epoch'],
                  'predicted_actions': ids_to_actions(greedy[0].tolist()),
                  'language_tokens': tokens, 'entity_labels': labels,
                  'display_token_indices': ti, 'display_entity_indices': ei,
                  'display_entity_labels': short}
        for direction in ('language_to_entity', 'entity_to_language'):
            w = details['encoder'][direction]
            if w is None:
                continue
            w = w[0].cpu().numpy()
            assert w.shape[0] == 4 and np.isfinite(w).all()
            np.testing.assert_allclose(w.sum(-1), 1, atol=1e-6)
            arrays[variant + '_' + direction] = w
            record[direction] = w.mean(0).tolist()
        records[variant] = record
    assert records['m5a']['language_tokens'] == records['m5b']['language_tokens']
    assert records['m5a']['entity_labels'] == records['m5b']['entity_labels']
    np.savez_compressed(OUT / 'fig4_attention_heads.npz', **arrays)
    mats = [np.array(records['m5a']['language_to_entity'])[np.ix_(ti, ei)],
            np.array(records['m5b']['language_to_entity'])[np.ix_(ti, ei)],
            np.array(records['m5b']['entity_to_language'])[np.ix_(ei, ti)]]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), layout='constrained', gridspec_kw={'width_ratios': [1, 1, 0.9]})
    vmax = max(m.max() for m in mats)
    for i, (ax, mat) in enumerate(zip(axes, mats)):
        im = ax.imshow(mat, cmap='Blues', vmin=0, vmax=vmax, aspect='auto', interpolation='nearest')
        reverse = i == 2
        ax.set_xticks(range(mat.shape[1]), [tokens[j] for j in ti] if reverse else short,
                      rotation=55, ha='right', fontsize=8)
        ax.set_yticks(range(mat.shape[0]), short if reverse else [tokens[j] for j in ti], fontsize=8)
        ax.set_xlabel('Language keys' if reverse else 'Entity keys')
        ax.set_ylabel('Entity queries' if reverse else 'Language queries')
        ax.set_title(['(a) M5-A\nLanguage → Entity', '(b) M5-B\nLanguage → Entity', 'M5-B\nEntity → Language'][i], fontsize=10)
        ax.tick_params(length=0)
    fig.suptitle('Instruction: "' + sample['instruction'] + '"', fontsize=12)
    fig.colorbar(im, ax=axes, shrink=.78, pad=.025, label='Mean attention weight')
    save(fig, 'fig4_attention_compare')
    dump('fig4_attention_source.json', {'sample': sample, 'selection': 'Shortest validation instruction containing a color and shape; sample ID breaks ties. No outcome-based selection.',
          'aggregation': 'Mean of four pre-dropout softmax heads, eval mode. Encoder fusion is independent of decoder steps.',
          'display': 'All instruction words; object/container entities only. Special tokens, punctuation, map, robot and obstacles omitted. Original probabilities are NOT renormalized. Shared color scale.',
          'validation_sha256': sha('data/validation.jsonl'), 'models': records})
    print('Figure 4:', sample['sample_id'], sample['instruction'])


def scaling():
    historical = torch.load('outputs/m5b/baseline_last.pt', map_location='cpu', weights_only=False)
    # Only a locally produced training checkpoint is loaded here.
    optimizer = historical.get('optimizer', historical.get('optimizer_state_dict'))
    if optimizer is None:
        raise ValueError(f'Optimizer state missing; keys: {list(historical)}')
    steps = {int(v['step']) for v in optimizer['state'].values() if 'step' in v}
    assert steps == {3150}, steps
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout='constrained')
    export, metadata = [], {}
    for size, run, color, style in [(2000, 'm5b', '#486A89', '-'), (5000, 'm5b_5000', '#65836B', '--'), (10000, 'm5b_10000', '#A37950', '-.')]:
        path = f'outputs/{run}/history.csv'
        with open(path, encoding='utf-8', newline='') as f:
            raw = list(csv.DictReader(f))
        assert len(raw) == 50
        rows = []
        for r in raw:
            epoch = int(r['epoch'])
            updates = epoch * math.ceil(size / 32)
            if size != 2000:
                assert int(r['optimizer_steps']) == updates
            if not r['task_success_rate']:
                continue
            rows.append({'model': f'D{size}', 'epoch': epoch, 'optimizer_steps': updates,
                         'validation_tsr_percent': 100 * float(r['task_success_rate']),
                         'step_source': 'reconstructed_epoch_x_63' if size == 2000 else 'logged'})
        assert len(rows) == 25
        x = [r['optimizer_steps'] for r in rows]
        y = [r['validation_tsr_percent'] for r in rows]
        ax.plot(x, y, color=color, linestyle=style, linewidth=1.6, label=f'D{size}')
        best = max(rows, key=lambda r: r['validation_tsr_percent'])  # first maximum
        ax.scatter(best['optimizer_steps'], best['validation_tsr_percent'], marker='o', s=42,
                   facecolor='white', edgecolor=color, linewidth=1.7, zorder=5)
        ax.annotate(f"{best['validation_tsr_percent']:.2f}%", (best['optimizer_steps'], best['validation_tsr_percent']),
                    xytext=(0, 9), textcoords='offset points', ha='center', color=color, fontsize=9)
        export.extend(rows)
        metadata[f'D{size}'] = {'history': path, 'sha256': sha(path), 'best_first_occurrence': best,
                                 'total_steps': len(raw) * math.ceil(size / 32)}
    ax.set(xlabel='Optimizer steps', ylabel='Validation task success rate (%)', xlim=(0, 16500), ylim=(0, 46))
    ax.set_xticks([0, 3000, 6000, 9000, 12000, 15000])
    ax.grid(axis='y', color='#DEDEDE', linewidth=.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower right')
    save(fig, 'fig5_data_scaling_curve')
    with (OUT / 'fig5_data_scaling_curve.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(export[0]))
        writer.writeheader(); writer.writerows(export)
    dump('fig5_data_scaling_source.json', {'runs': metadata, 'validation_samples': 300,
         'note': 'Only observed validation evaluations (every 2 epochs); straight lines connect observations; no smoothing or imputed TSR. Circles mark first occurrence of maximal TSR, not necessarily the selected checkpoint under EM/loss tie-breaking.',
         'D2000_step_verification': {'rule': 'epoch * ceil(2000/32) = epoch * 63; drop_last=False, one optimizer update per batch', 'adamw_final_steps': sorted(steps), 'checkpoint_sha256': sha('outputs/m5b/baseline_last.pt')}})
    print('Figure 5:', {k: v['best_first_occurrence'] for k, v in metadata.items()})


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    attention()
    scaling()
