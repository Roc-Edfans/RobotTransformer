import tempfile
import unittest
from pathlib import Path
import torch
from models.pointer import PointerActionHead
from models import build_model
from learning.data import load_splits, make_loader, batch_logits, token_loss
from learning.tokenizer import Tokenizer, ids_to_actions
from evaluate import load_checkpoint, predict
from train import save_checkpoint


class PointerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.samples=load_splits(splits=['train'])['train']
        cls.tok=Tokenizer.build(cls.samples);cls.tok.architecture='m4'
        cls.config={'architecture':'m4','model':{'dropout':0.}}

    def test_joint_probability_math_mask_and_gradient(self):
        head=PointerActionHead(4)
        with torch.no_grad():
            for p in head.parameters():p.zero_()
        hidden=torch.randn(2,3,4,requires_grad=True);entities=torch.randn(2,10,4)
        present=torch.zeros(2,10,dtype=torch.bool);present[0,[0,2,6]]=True
        logp,detail=head(hidden,entities,present,True)
        torch.testing.assert_close(logp.exp().sum(-1),torch.ones(2,3))
        self.assertAlmostEqual(logp[0,0,2].exp().item(),.2/3,places=6)
        self.assertAlmostEqual(logp[0,0,12].exp().item(),.2/2,places=6)
        self.assertEqual(logp[0,0,3].exp().item(),0)
        self.assertEqual(logp[0,0,:2].exp().sum().item(),0)
        self.assertEqual(detail['grasp_log_probs'].shape[-1],6)
        # No candidates: parameterized types unavailable, other types normalize safely.
        torch.testing.assert_close(logp[1,:,18:].exp(),torch.full((3,3),1/3))
        loss=token_loss(logp,torch.tensor([[2,12,20],[18,19,20]]),True)
        loss.backward();self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_nll_equals_factorization_and_joint_greedy(self):
        head=PointerActionHead(4)
        x=torch.randn(1,1,4);e=torch.randn(1,10,4);present=torch.ones(1,10,dtype=torch.bool)
        p,d=head(x,e,present,True)
        torch.testing.assert_close(-p[0,0,5],-d['type_log_probs'][0,0,0]-d['move_log_probs'][0,0,3])
        torch.testing.assert_close(-p[0,0,18],-d['type_log_probs'][0,0,2])
        with torch.no_grad():
            for parameter in head.parameters():parameter.zero_()
            head.action_type.bias.copy_(torch.tensor([2.,0.,1.,0.,0.]))
        p,d=head(x,e,present,True)
        self.assertEqual(d['type_log_probs'].argmax(-1).item(),0)
        self.assertEqual(p.argmax(-1).item(),18)

    def test_entity_gather_mapping_and_no_rule_filter(self):
        b=next(iter(make_loader(self.samples[:3],self.tok,3)))
        model=build_model(self.tok,self.config).eval()
        (encoded,entities,present),_=model.encode(b['src_ids'],b['src_padding_mask'])
        for bi,s in enumerate(self.samples[:3]):
            rows=b['src_ids'][bi]
            for pos,row in enumerate(rows):
                if row[1] in (3,4):
                    idx=int(row[2])-1
                    self.assertTrue(present[bi,idx]);torch.testing.assert_close(entities[bi,idx],encoded[bi,pos])
            self.assertEqual(present[bi].sum().item(),len(s['initial_state']['objects'])+len(s['initial_state']['containers']))
        changed=b['src_ids'].clone();changed[...,14:17]=1 # grasped/full flags cannot remove candidates
        self.assertTrue(torch.equal(present,model.encode(changed,b['src_padding_mask'])[0][2]))

    def test_training_checkpoint_and_action_interface(self):
        b=next(iter(make_loader(self.samples[:3],self.tok,3)))
        model=build_model(self.tok,self.config).eval()
        logp=batch_logits(model,b);loss=token_loss(logp,b['target_ids'],True);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'p.pt';save_checkpoint(path,model,self.tok,self.config,0)
            restored,tok,_=load_checkpoint(path)
            safe={k:self.samples[0][k] for k in ('instruction','initial_state')}
            self.assertEqual(predict(model,self.tok,safe,5),predict(restored,tok,safe,5))
        for i in range(2,21):self.assertIn(ids_to_actions([i])[0]['name'],['MOVE','GRASP','RELEASE','RETURN','EOS'])
