"""Post-training pointer score examples and comparable teacher-forced metrics."""
import json
from pathlib import Path
import torch
from evaluate import load_checkpoint,teacher_metrics,evaluate_samples
from learning.data import load_splits,make_loader,source_padding_mask
from models.entity_encoder import EntityTransformer
from learning.existence_mask import apply_existence_mask


def main():
    root=Path('outputs/m4');torch.set_num_threads(4);torch.set_num_interop_threads(1)
    splits=load_splits(splits=['train','validation']);result={}
    for name,path in [('M2','checkpoints/baseline_best.pt'),('M2-A','checkpoints/diagnosis_a_best.pt'),('M3','checkpoints/m3_best.pt')]:
     m,t,_=load_checkpoint(path);result[name]={s:teacher_metrics(m,make_loader(rows,t,32)) for s,rows in splits.items()}
    (root/'reference_teacher_metrics.json').write_text(json.dumps(result,indent=2))
    m,t,_=load_checkpoint('checkpoints/m4_best.pt');examples=[]
    with torch.no_grad():
     for s in splits['validation'][:12]:
      x=torch.tensor([t.encode(s)],dtype=torch.float32);mask=source_padding_mask(x);memory,_=m.encode(x,mask)
      hidden,_=EntityTransformer.decode(m,torch.ones(1,1,dtype=torch.long),memory[0],mask)
      p,d=m.pointer(hidden,memory[1],memory[2],True)
      examples.append({'sample_id':s['sample_id'],'instruction':s['instruction'],'first_expert_action':s['actions'][0], 'first_predicted_token':int(p[0,0].argmax()),'type_probabilities':d['type_log_probs'][0,0].exp().tolist(),'move_entity_probabilities':d['move_log_probs'][0,0].exp().tolist(),'grasp_entity_probabilities':d['grasp_log_probs'][0,0].exp().tolist(),'present':d['present'][0].tolist()})
    (root/'pointer_examples.json').write_text(json.dumps(examples,indent=2))

    # Evaluation-only M3 structural-mask control: no weight changes or feasibility rules.
    masked_results={}
    for label,path in [('M3-16','checkpoints/m3_best.pt'),('M3-50','checkpoints/m3_50_best.pt')]:
     model,tok,_=load_checkpoint(path)
     tok = apply_existence_mask(model, tok)
     metrics,_=evaluate_samples(model,tok,splits['validation'])
     masked_results[label]=metrics
    (root/'m3_existence_mask_control.json').write_text(json.dumps(masked_results,indent=2))


if __name__ == '__main__':
    main()
