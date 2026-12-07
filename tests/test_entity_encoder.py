import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from models import build_model
from models.entity_encoder import encode_entities, entity_index
from learning.tokenizer import Tokenizer, action_ids
from learning.data import load_splits, make_loader, batch_logits, token_loss
from evaluate import predict, load_checkpoint
from train import save_checkpoint


class EntityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.samples = load_splits(splits=['train'])['train']
        cls.tok = Tokenizer.build(cls.samples)
        cls.tok.architecture = 'm3'
        cls.config = {'architecture': 'm3', 'model': {'dropout': 0.}}

    def test_attributes_and_coordinates(self):
        state = self.samples[0]['initial_state']
        rows = encode_entities(state, self.tok.token_to_id)
        self.assertEqual(rows[0][12:14], [state['width'], state['height']])
        for obj in state['objects']:
            r = next(r for r in rows if r[1] == 3 and r[2] == entity_index(obj['id']))
            self.assertEqual(r[3], self.tok.token_to_id[obj['color']])
            self.assertEqual(r[4], self.tok.token_to_id[obj['shape']])
            self.assertEqual(r[5], entity_index(obj['container_id']))
            self.assertEqual(r[8:10], [obj['position'][0]/9,obj['position'][1]/9])
            self.assertEqual(r[14], float(obj['is_grasped']))
        for box in state['containers']:
            r = next(r for r in rows if r[1] == 4 and r[2] == entity_index(box['id']))
            self.assertEqual(r[15:17], [box['capacity'], bool(box['object_ids'])])
            self.assertEqual(r[17:], [float(f'object_{i}' in box['object_ids']) for i in range(6)])

    def test_local_change_and_whitelist(self):
        s = copy.deepcopy(self.samples[0]); before = self.tok.encode(s)
        for key in set(s)-{'instruction','initial_state'}: s[key] = 'poison'
        self.assertEqual(before,self.tok.encode(s))
        s['initial_state']['objects'].reverse()
        self.assertEqual(before,self.tok.encode(s))
        obj=s['initial_state']['objects'][0]
        obj['color']='red' if obj['color']!='red' else 'blue'
        after=self.tok.encode(s)
        self.assertEqual(sum(a!=b for a,b in zip(before,after)),1)

    def test_id_action_mapping(self):
        for i in range(6):
            self.assertEqual(entity_index(f'object_{i}'),i+1)
            self.assertEqual(action_ids([{'name':'MOVE','entity_id':f'object_{i}'}]),[2+i])
        for i in range(4): self.assertEqual(entity_index(f'container_{i}'),7+i)

    def test_batch_padding_and_backward(self):
        b=next(iter(make_loader(self.samples[:8],self.tok,8)))
        self.assertEqual(b['src_ids'].shape[-1],23)
        for i,s in enumerate(self.samples[:8]):
            length=len(self.tok.encode(s))
            self.assertFalse(b['src_padding_mask'][i,:length].any())
            self.assertTrue(b['src_padding_mask'][i,length:].all())
        model=build_model(self.tok,self.config)
        logits=batch_logits(model,b)
        self.assertEqual(logits.shape,(*b['target_ids'].shape,21))
        token_loss(logits,b['target_ids']).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        # Same color/shape table is used by language and entity encoding.
        self.assertFalse(hasattr(model,'color_embedding'))
        model.eval()
        src=b['src_ids'].clone();src[b['src_padding_mask']]=src[0,0].clone()
        torch.testing.assert_close(logits,model(src,b['decoder_input_ids'],b['src_padding_mask'],b['target_padding_mask']))

    def test_checkpoint_and_unconstrained_inference(self):
        model=build_model(self.tok,self.config).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'m3.pt';save_checkpoint(path,model,self.tok,self.config,0)
            restored,tok,_=load_checkpoint(path)
            safe={k:self.samples[0][k] for k in ('instruction','initial_state')}
            with patch('dataset.expert_planner.plan',side_effect=AssertionError('oracle')),patch('dataset.referent_resolver.resolve_subtask',side_effect=AssertionError('oracle')):
                self.assertEqual(predict(model,self.tok,safe,5),predict(restored,tok,safe,5))

    def test_robot_and_single_cell_normalization(self):
        state=copy.deepcopy(self.samples[0]['initial_state'])
        state['robot'].update(holding='object_2',position=[3,6],initial_position=[9,0])
        state['interaction_target']='container_1'
        r=encode_entities(state,self.tok.token_to_id)[1]
        self.assertEqual(r[6:12],[3,8,1/3,2/3,1.,0.])
        state['width']=1;state['height']=1;state['robot']['position']=[0,0]
        self.assertEqual(encode_entities(state,self.tok.token_to_id)[1][8:10],[0.,0.])
