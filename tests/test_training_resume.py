"""Interrupted and uninterrupted training must produce identical parameters."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch,yaml
import train
from learning.data import load_splits
from learning.tokenizer import Tokenizer
class ResumeTests(unittest.TestCase):
 def test_optimizer_rng_and_loader_resume(self):
  torch.set_num_threads(2)
  samples=load_splits(splits=['train'])['train'][:4]
  tok=Tokenizer.build(samples);tok.architecture='m4'
  base=yaml.safe_load(Path('configs/m4.yaml').read_text());base.update(max_epochs=2,min_epochs=2,validation_interval=1,batch_size=2)
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);full=root/'full';partial=root/'partial';full.mkdir();partial.mkdir()
   config=dict(base,checkpoint=str(full/'best.pt'))
   train.run_experiment('baseline',samples,samples,tok,config,full)
   config=dict(base,checkpoint=str(partial/'best.pt'))
   original=train.train_epoch;calls=0
   def interrupted(*args):
    nonlocal calls
    calls+=1
    if calls==2:raise RuntimeError('simulated interruption')
    return original(*args)
   with patch.object(train,'train_epoch',interrupted):
    with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
     train.run_experiment('baseline',samples,samples,tok,config,partial)
   train.run_experiment('baseline',samples,samples,tok,config,partial,resume=True)
   a=torch.load(full/'baseline_last.pt',weights_only=True)
   b=torch.load(partial/'baseline_last.pt',weights_only=True)
   for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
   self.assertTrue(torch.equal(a['torch_rng'],b['torch_rng']))
   self.assertTrue(torch.equal(a['loader_rng'],b['loader_rng']))
