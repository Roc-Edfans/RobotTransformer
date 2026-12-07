import unittest
from evaluate import sequence_diagnostics,group_labels
class DiagnosisTests(unittest.TestCase):
 def test_entity_and_type_metrics(self):
  sample={'actions':[{'name':'MOVE','entity_id':'object_0'},{'name':'EOS','entity_id':None}], 'initial_state':{'objects':[{},{}],'containers':[{}]}}
  r=sequence_diagnostics(sample,[{'name':'MOVE','entity_id':'object_1'},{'name':'EOS','entity_id':None}])
  self.assertFalse(r['first_entity_accuracy']); self.assertFalse(r['first_action_accuracy']); self.assertTrue(r['action_types_accuracy']); self.assertEqual(r['random_entity_reference'],.5)
 def test_pure_attribute_excludes_extra_conditions(self):
  s={'num_subtasks':1,'task':{'subtasks':[{'target':{'mode':'color','position':None,'reference':None,'occupied':None}}]},'difficulty':{'reasoning':['attribute'],'has_coordinate':False,'container_state_reasoning':False,'dynamic_reference':False,'duplicate_attributes':False}}
  self.assertIn('pure_attribute',group_labels(s))
  s['task']['subtasks'][0]['target']['position']=[1,2]
  self.assertNotIn('pure_attribute',group_labels(s))
  s['task']['subtasks'][0]['target']['position']=None
  s['task']['subtasks'][0]['target']['occupied']=False
  self.assertNotIn('pure_attribute',group_labels(s))
