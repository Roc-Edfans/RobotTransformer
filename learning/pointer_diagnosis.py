"""Independent first-target task: BOS only, no teacher-forced action history."""
import csv,json,random,time
from pathlib import Path
import torch,yaml
from models import build_model
from learning.tokenizer import Tokenizer
from learning.data import load_splits,make_loader
from evaluate import group_labels
from train import seed_all


def main():
    root=Path('outputs/m4');config=yaml.safe_load(Path('configs/m4.yaml').read_text())
    torch.set_num_threads(4);torch.set_num_interop_threads(1);seed_all(42)
    splits=load_splits(splits=['train','validation']);tok=Tokenizer.build(splits['train']);tok.architecture='m4'
    subset=random.Random(42).sample(splits['train'],512)
    assert all(s['actions'][0]['name']=='MOVE' for s in splits['train']+splits['validation'])
    (root/'first_entity_samples.json').write_text(json.dumps([s['sample_id'] for s in subset]))
    model=build_model(tok,config);optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loader=make_loader(subset,tok,32,True,42)
    def scores(batch):
     ids=torch.ones((batch['src_ids'].size(0),1),dtype=torch.long)
     p=model(batch['src_ids'],ids,batch['src_padding_mask'])[:,0,2:12]
     return p-p.logsumexp(-1,keepdim=True)
    def measure(samples):
     model.eval();correct=[]
     with torch.no_grad():
      for b in make_loader(samples,tok,32):correct.extend((scores(b).argmax(-1)+2==b['target_ids'][:,0]).tolist())
     result={}
     for label in ['all','single_subtask','pure_attribute','distance']:
      flags=[c for c,s in zip(correct,samples) if label=='all' or label in group_labels(s)]
      result[label]={'samples':len(flags),'accuracy':sum(flags)/len(flags) if flags else None}
     return result
    best=-1;start=time.perf_counter();best_state=None
    with (root/'first_entity_history.csv').open('w',newline='') as f:
     writer=csv.DictWriter(f,fieldnames=['epoch','train_loss','subset_accuracy','validation_accuracy','seconds']);writer.writeheader()
     for epoch in range(1,31):
      t=time.perf_counter();model.train();loss_sum=0
      for b in loader:
       optim.zero_grad(set_to_none=True);p=scores(b);loss=torch.nn.functional.nll_loss(p,b['target_ids'][:,0]-2)
       loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optim.step();loss_sum+=loss.item()*len(p)
      train=measure(subset);val=measure(splits['validation']);accuracy=val['all']['accuracy']
      if accuracy>best:best=accuracy;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
      writer.writerow(dict(epoch=epoch,train_loss=loss_sum/512,subset_accuracy=train['all']['accuracy'],validation_accuracy=accuracy,seconds=time.perf_counter()-t));f.flush()
      print('first_entity',epoch,accuracy,flush=True)
    model.load_state_dict(best_state)
    result={'epochs':30,'train_samples':512,'seed':42,'best_epoch':best_epoch,'wall_seconds':time.perf_counter()-start,'subset':measure(subset),'train_full':measure(splits['train']),'validation':measure(splits['validation']),'weights_used_for_formal_training':False}
    (root/'first_entity_metrics.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
