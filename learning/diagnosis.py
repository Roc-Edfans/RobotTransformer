"""Train/validation-only diagnosis; no test-driven model selection."""
import json,argparse
from collections import Counter
from pathlib import Path
import torch
from evaluate import load_checkpoint,evaluate_samples,teacher_metrics,predict,permutation_diagnostics
from learning.data import load_splits,make_loader


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint')
    parser.add_argument('--label',default='m3')
    parser.add_argument('--output',default='outputs/diagnosis')
    parser.add_argument('--existence-mask', action='store_true')
    parser.add_argument('--warmup', action='store_true', help='Warm up batch-one decoding before measuring latency')
    parser.add_argument('--validation-only', action='store_true', help='Evaluate the frozen validation split only')
    args=parser.parse_args()
    if args.validation_only and not args.checkpoint:
     parser.error('--validation-only requires an explicit --checkpoint')
    if args.checkpoint and not Path(args.checkpoint).is_file():
     parser.error(f'Checkpoint not found: {args.checkpoint}')
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    results={}
    runs=[(args.label,args.checkpoint)] if args.checkpoint else [('original','checkpoints/baseline_best.pt'),('a','checkpoints/diagnosis_a_best.pt')]
    for name,path in runs:
     if not Path(path).exists():
      continue
     model,tok,cp=load_checkpoint(path)
     config=cp['config']
     split_names=['validation'] if args.validation_only else ['train','validation']
     splits=load_splits(config['data_dir'], split_names, config.get('train_file'))
     if args.existence_mask:
      from learning.existence_mask import apply_existence_mask
      tok=apply_existence_mask(model,tok)
     if args.warmup:
      predict(model,tok,splits[split_names[0]][0],config['max_decode_steps'])
     result={'epoch':cp['epoch'],'parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'splits':{},'token_statistics':{k:tok.statistics(v) for k,v in splits.items()},
             'timing_protocol':'batch=1, CPU wall time including input encoding and greedy decode, excluding replay; '+('one explicit warmup' if args.warmup else 'no explicit warmup')}
     for split,samples in splits.items():
      tf=teacher_metrics(model,make_loader(samples,tok,config['batch_size']))
      ar,records=evaluate_samples(model,tok,samples,config['max_decode_steps'])
      reference=Counter(next((a['entity_id'] for a in s['actions'] if a.get('entity_id')),None) for s in samples)
      predicted=Counter(next((a['entity_id'] for a in r['predicted_actions'] if a.get('entity_id')),None) for r in records)
      result['splits'][split]={'teacher_forced':tf,'autoregressive':ar,'first_entity_label_counts':{str(k):v for k,v in reference.items()},'first_entity_prediction_counts':{str(k):v for k,v in predicted.items()}}
      if split=='train':
       majority=reference.most_common(1)[0][0]
      elif 'train' in splits:
       result['train_majority_entity_validation_accuracy']=sum(next((a['entity_id'] for a in s['actions'] if a.get('entity_id')),None)==majority for s in samples)/len(samples)
      result.setdefault('id_permutation', {})[split]=permutation_diagnostics(model,tok,samples,records)
      if split=='validation': result['validation_id_permutation']=result['id_permutation'][split]
      target=root/f'{name}_{split}_predictions.jsonl'
      pending=target.with_suffix('.tmp')
      pending.write_text('\n'.join(json.dumps(r) for r in records),encoding='utf-8')
      pending.replace(target)
     results[name]=result
     temporary=root/'metrics.tmp'
     temporary.write_text(json.dumps(results,indent=2),encoding='utf-8')
     temporary.replace(root/'metrics.json')
     print(name,result['splits']['validation']['autoregressive']['first_entity_accuracy'],result['splits']['validation']['autoregressive']['task_success_rate'],flush=True)
    # Custom checkpoint runs do not touch any old test predictions.
    if args.checkpoint:
     raise SystemExit(0)
    # Reuse previously published predictions only, no new test inference for A/B.
    old=[json.loads(x) for x in Path('outputs/baseline/predictions.jsonl').read_text().splitlines()]
    pairs={}
    for r in old:
     if r['split']=='test_counterfactual': pairs.setdefault(r['pair_id'],[]).append(r)
    summary={}
    for kind in ['all','position','color','occupancy','language']:
     ps=[p for p in pairs.values() if kind=='all' or p[0]['counterfactual_type']==kind]
     summary[kind]={'pairs':len(ps),'prediction_change_rate':sum(p[0]['predicted_actions']!=p[1]['predicted_actions'] for p in ps)/len(ps),'pair_success_rate':sum(all(r['success'] for r in p) for p in ps)/len(ps)}
    (root/'original_counterfactual.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
