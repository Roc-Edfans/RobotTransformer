import unittest
from copy import deepcopy

import torch

from environment import Action, GridEnvironment, execute
from environment.entities import Container, Object, Robot
from learning.physics_constraint import ACTIONS, check_physics, rollout
from learning.tokenizer import ACTION_TO_ID, ACTION_TOKENS


def scene():
    return GridEnvironment(8, 7, Robot((0, 0), (0, 0)),
                           [Object('object_0', 'red', 'cube', (2, 1)),
                            Object('object_1', 'blue', 'sphere', (5, 1), container_id='container_0')],
                           [Container('container_0', 'green', (5, 1), 1, ['object_1']),
                            Container('container_1', 'yellow', (5, 4), 1)])


class ScriptedModel:
    def __init__(self, scores):
        self.scores = scores
        self.encoded = 0
        self.histories = []
        self.memory = object()

    def encode(self, source, padding):
        self.encoded += 1
        return self.memory, None

    def decode(self, history, memory):
        assert memory is self.memory
        self.histories.append(history[0].tolist())
        vector = torch.full((1, 1, len(ACTION_TOKENS)), -torch.inf)
        for token, score in self.scores[len(self.histories) - 1].items():
            vector[0, 0, ACTION_TO_ID[token]] = score
        return vector, None


class BlindTokenizer:
    def encode(self, sample):
        assert set(sample) == {'initial_state', 'instruction'}
        return [[1.0]]


class PhysicsTests(unittest.TestCase):
    def inspect(self, env):
        before = env.snapshot()
        outcomes = check_physics(env, ACTIONS)
        self.assertEqual(outcomes, {idx: execute(deepcopy(env), act) for idx, act in ACTIONS.items()})
        self.assertEqual(env.snapshot(), before)
        return {ACTION_TOKENS[idx]: outcome for idx, outcome in outcomes.items()}

    def test_grasp_requires_correct_entity_and_distance(self):
        env = scene()
        result = self.inspect(env)
        self.assertEqual(result['RELEASE'].reason, 'NOT_HOLDING')
        self.assertEqual(result['GRASP_object_0'].reason, 'NOT_AT_OBJECT')
        self.assertEqual(result['GRASP_object_5'].reason, 'UNKNOWN_OBJECT')
        self.assertEqual(result['MOVE_container_3'].reason, 'UNKNOWN_ENTITY')
        self.assertTrue(execute(env, Action('MOVE', 'object_0')).success)
        result = self.inspect(env)
        self.assertTrue(result['GRASP_object_0'].success)
        self.assertEqual(result['GRASP_object_1'].reason, 'NOT_AT_OBJECT')
        self.assertTrue(execute(env, Action('GRASP', 'object_0')).success)
        result = self.inspect(env)
        self.assertEqual(result['GRASP_object_1'].reason, 'ALREADY_HOLDING')
        self.assertEqual(result['MOVE_object_0'].reason, 'TARGET_IS_HELD')
        self.assertTrue(result['EOS'].success)
        self.assertTrue(result['RETURN'].success)

    def test_full_container_visit_is_legal_and_release_is_not(self):
        env = scene()
        for act in (Action('MOVE', 'object_0'), Action('GRASP', 'object_0')):
            self.assertTrue(execute(env, act).success)
        self.assertEqual(self.inspect(env)['RELEASE'].reason, 'NO_CONTAINER_TARGET')
        self.assertTrue(self.inspect(env)['MOVE_container_0'].success)
        execute(env, Action('MOVE', 'container_0'))
        self.assertEqual(self.inspect(env)['RELEASE'].reason, 'CONTAINER_FULL')
        execute(env, Action('MOVE', 'container_1'))
        self.assertTrue(self.inspect(env)['RELEASE'].success)
        env.robot.position = (0, 0)
        env.objects[env.robot.holding].position = env.robot.position
        self.assertEqual(self.inspect(env)['RELEASE'].reason, 'NOT_AT_CONTAINER')

    def test_unreachable_move_and_return(self):
        env = GridEnvironment(6, 5, Robot((0, 0), (5, 0)),
                              [Object('object_0', 'red', 'cube', (4, 2)), Object('object_1', 'blue', 'sphere', (1, 2))],
                              [], [(2, y) for y in range(5)])
        result = self.inspect(env)
        self.assertEqual(result['MOVE_object_0'].reason, 'UNREACHABLE_TARGET')
        self.assertTrue(result['MOVE_object_1'].success)
        self.assertEqual(result['RETURN'].reason, 'UNREACHABLE_TARGET')

    def test_joint_mask_and_static_memory_with_live_state(self):
        scores = [{'MOVE_object_0': 2, 'EOS': 1},
                  {'GRASP_object_1': 3, 'GRASP_object_0': 2, 'EOS': 1},
                  {'RELEASE': 3, 'EOS': 2}]
        model = ScriptedModel(scores)
        state = scene().snapshot()
        result = rollout(model, BlindTokenizer(), 'Pick up the red cube.', state, constrained=True)
        self.assertEqual(model.encoded, 1)
        self.assertEqual(model.histories[-1], [ACTION_TO_ID[x] for x in ('BOS', 'MOVE_object_0', 'GRASP_object_0')])
        self.assertEqual(result.termination, 'EOS')
        self.assertEqual([a['name'] for a in result.actions], ['MOVE', 'GRASP', 'EOS'])
        self.assertEqual([(e['replacement'], e['reason']) for e in result.mask_events],
                         [('GRASP_object_0', 'NOT_AT_OBJECT'), ('EOS', 'NO_CONTAINER_TARGET')])
        baseline = rollout(ScriptedModel(scores), BlindTokenizer(), 'Pick up the red cube.', state, constrained=False)
        self.assertEqual(baseline.termination, 'PHYSICAL_FAILURE')
        self.assertEqual(baseline.execution_reason, 'NOT_AT_OBJECT')
        self.assertEqual(len(baseline.actions), 2)

    def test_no_candidate_and_step_limit(self):
        state = scene().snapshot()
        unavailable = rollout(ScriptedModel([{'BOS': 10}]), BlindTokenizer(), '', state, constrained=True)
        self.assertEqual(unavailable.termination, 'NO_AVAILABLE_ACTION')
        self.assertEqual(unavailable.execution_reason, 'NO_FINITE_MODEL_CANDIDATE')
        rejected = rollout(ScriptedModel([{'RELEASE': 2}]), BlindTokenizer(), '', state, constrained=True)
        self.assertEqual(rejected.termination, 'NO_AVAILABLE_ACTION')
        self.assertEqual(rejected.execution_reason, 'NO_PHYSICALLY_LEGAL_CANDIDATE')
        self.assertEqual(rejected.actions, [])
        self.assertEqual(rejected.mask_events[0]['reason'], 'NOT_HOLDING')
        self.assertIsNone(rejected.mask_events[0]['replacement'])
        limited = rollout(ScriptedModel([{'RETURN': 2}]), BlindTokenizer(), '', state, max_steps=1, constrained=True)
        self.assertEqual(limited.termination, 'STEP_LIMIT')
        self.assertEqual(len(limited.actions), 1)
