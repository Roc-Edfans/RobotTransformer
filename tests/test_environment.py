import unittest
from collections import deque
from copy import deepcopy
import random
from environment import GridEnvironment, Action, execute, execute_sequence
from environment.entities import Robot, Object, Container
from environment.astar import astar, neighbors, manhattan


def fixture():
    return GridEnvironment(7, 6, Robot((0, 0), (0, 0)),
        [Object("o1", "red", "cube", (2, 1)), Object("o2", "blue", "sphere", (2, 4))],
        [Container("c1", "green", (5, 1)), Container("c2", "yellow", (5, 4))], [(3, 2), (3, 3)])


def bfs(start, goal, width, height, blocked):
    if start in blocked or goal in blocked:
        return None
    queue, seen = deque([(start, 0)]), {start}
    while queue:
        p, distance = queue.popleft()
        if p == goal:
            return distance
        for n in neighbors(p):
            if 0 <= n[0] < width and 0 <= n[1] < height and n not in blocked and n not in seen:
                seen.add(n)
                queue.append((n, distance+1))
    return None


class EnvironmentTests(unittest.TestCase):
    def perform(self, env, name, target=None):
        before = env.robot.position
        blocked = env.blocked_cells()
        result = execute(env, Action(name, target))
        self.assertTrue(result.success, result.reason)
        env.validate()
        if result.path:
            self.assertEqual(result.path[0], before)
            self.assertEqual(result.path[-1], env.robot.position)
            self.assertTrue(all(p not in blocked for p in result.path))
            self.assertTrue(all(manhattan(a, b) == 1 for a, b in zip(result.path, result.path[1:])))
        return result

    def fail(self, env, name, target, reason):
        before = deepcopy(env.snapshot())
        result = execute(env, Action(name, target))
        self.assertFalse(result.success)
        self.assertEqual(result.reason, reason)
        self.assertEqual(env.snapshot(), before)

    def deliver(self, env, oid="o1", cid="c1"):
        self.perform(env, "MOVE", oid)
        self.perform(env, "GRASP", oid)
        self.perform(env, "MOVE", cid)
        self.assertEqual(env.objects[oid].position, env.robot.position)
        self.perform(env, "RELEASE")
        self.assertEqual(env.objects[oid].position, env.containers[cid].position)
        self.assertEqual(env.objects[oid].container_id, cid)
        self.assertIn(oid, env.containers[cid].object_ids)
        self.assertFalse(env.objects[oid].is_grasped)
        self.assertIsNone(env.robot.holding)

    def test_random_initialization_and_reproducibility(self):
        for seed in range(100):
            env = GridEnvironment.random(seed=seed)
            env.validate()
            self.assertEqual(env.snapshot(), GridEnvironment.random(seed=seed).snapshot())
            self.assertTrue(3 <= len(env.objects) <= 6)
            self.assertTrue(2 <= len(env.containers) <= 4)
            cells = [env.robot.position, *env.obstacles,
                     *(o.position for o in env.objects.values()), *(c.position for c in env.containers.values())]
            self.assertEqual(len(cells), len(set(cells)))
            for entity in [*env.objects, *env.containers]:
                path = env.plan_to_entity(entity)
                self.assertIsNotNone(path)
                self.assertIn(path[-1], env.interaction_positions(entity))
        self.assertNotEqual(GridEnvironment.random(seed=1).snapshot(), GridEnvironment.random(seed=2).snapshot())

    def test_config_and_non_square_map(self):
        self.assertEqual(GridEnvironment.from_config().width, 10)
        env = GridEnvironment.random(width=12, height=7, seed=17)
        self.assertEqual((env.width, env.height), (12, 7))
        env.validate()

    def test_invalid_config_and_generation_limit(self):
        for kwargs in ({"width": 0}, {"obstacle_density": 1}, {"object_count": [-1, 2]},
                       {"container_capacity": 0}, {"width": 1, "height": 1},
                       {"width": 2, "height": 2, "object_count": 3, "container_count": 0,
                        "obstacle_density": 0, "max_generation_attempts": 2}):
            with self.assertRaises(ValueError):
                GridEnvironment.random(**kwargs)

    def test_astar_matches_bfs(self):
        rng = random.Random(31)
        for _ in range(250):
            width, height = rng.randint(2, 12), rng.randint(2, 12)
            blocked = {(x, y) for x in range(width) for y in range(height) if rng.random() < 0.3}
            start, goal = (rng.randrange(width), rng.randrange(height)), (rng.randrange(width), rng.randrange(height))
            path = astar(start, goal, width, height, blocked)
            distance = bfs(start, goal, width, height, blocked)
            if distance is None:
                self.assertIsNone(path)
            else:
                self.assertEqual(len(path)-1, distance)
                self.assertEqual((path[0], path[-1]), (start, goal))
                self.assertTrue(all(0 <= p[0] < width and 0 <= p[1] < height and p not in blocked for p in path))
                self.assertTrue(all(manhattan(a, b) == 1 for a, b in zip(path, path[1:])))

    def test_astar_endpoint_cases(self):
        self.assertEqual(astar((0, 0), (0, 0), 2, 2, set()), [(0, 0)])
        self.assertIsNone(astar((0, 0), (0, 0), 2, 2, {(0, 0)}))
        self.assertIsNone(astar((-1, 0), (0, 0), 2, 2, set()))
        self.assertIsNone(astar((0, 0), (1, 1), 2, 2, {(0, 1), (1, 0)}))

    def test_basic_grasp_and_following(self):
        env = fixture()
        self.perform(env, "MOVE", "o1")
        self.perform(env, "GRASP", "o1")
        self.assertEqual(env.robot.holding, "o1")
        self.assertTrue(env.objects["o1"].is_grasped)
        self.perform(env, "MOVE", "c1")
        self.assertEqual(env.objects["o1"].position, env.robot.position)
        self.perform(env, "RETURN")
        self.assertEqual(env.objects["o1"].position, env.robot.initial_position)

    def test_grasp_and_place(self):
        self.deliver(fixture())

    def test_multiple_deliveries_and_return(self):
        env = fixture()
        self.deliver(env)
        self.deliver(env, "o2", "c2")
        self.perform(env, "RETURN")
        self.assertEqual(env.robot.position, env.robot.initial_position)
        self.assertEqual(env.containers["c1"].object_ids, ["o1"])
        self.assertEqual(env.containers["c2"].object_ids, ["o2"])
        self.assertIsNone(env.robot.holding)

    def test_illegal_actions_are_atomic(self):
        env = fixture()
        self.fail(env, "GRASP", "o1", "NOT_AT_OBJECT")
        self.fail(env, "RELEASE", None, "NOT_HOLDING")
        self.fail(env, "MOVE", "missing", "UNKNOWN_ENTITY")
        self.fail(env, "GRASP", "c1", "UNKNOWN_OBJECT")
        self.fail(env, "BAD", None, "UNKNOWN_ACTION")
        self.fail(env, "EOS", "o1", "INVALID_ARGUMENTS")
        self.fail(env, "MOVE", None, "INVALID_ARGUMENTS")
        self.perform(env, "MOVE", "o1")
        self.perform(env, "GRASP", "o1")
        self.fail(env, "GRASP", "o2", "ALREADY_HOLDING")
        self.fail(env, "MOVE", "o1", "TARGET_IS_HELD")
        self.fail(env, "RELEASE", None, "NO_CONTAINER_TARGET")
        env.interaction_target = "c1"  # Explicitly exercise stale target validation.
        self.fail(env, "RELEASE", None, "NOT_AT_CONTAINER")

    def test_full_container(self):
        env = fixture()
        self.deliver(env)
        self.perform(env, "MOVE", "o2")
        self.perform(env, "GRASP", "o2")
        self.perform(env, "MOVE", "c1")
        self.fail(env, "RELEASE", None, "CONTAINER_FULL")
        self.assertEqual(env.robot.holding, "o2")
        self.assertEqual(env.containers["c1"].object_ids, ["o1"])

    def test_unreachable_target(self):
        env = GridEnvironment(5, 5, Robot((0, 0), (0, 0)),
            [Object("o", "red", "cube", (3, 3))], [], [(2, 3), (4, 3), (3, 2), (3, 4)])
        self.fail(env, "MOVE", "o", "UNREACHABLE_TARGET")
        env = GridEnvironment(5, 5, Robot((0, 0), (0, 0)),
            [Object("o", "red", "cube", (4, 4))], [], [(2, y) for y in range(5)])
        self.assertTrue(env.interaction_positions("o"))
        self.fail(env, "MOVE", "o", "UNREACHABLE_TARGET")

    def test_nearest_reachable_interaction(self):
        env = fixture()
        distances = [bfs(env.robot.position, p, env.width, env.height, env.blocked_cells())
                     for p in env.interaction_positions("o1")]
        path = env.plan_to_entity("o1")
        self.assertEqual(len(path)-1, min(d for d in distances if d is not None))
        self.perform(env, "MOVE", "o1")
        self.assertEqual(self.perform(env, "MOVE", "o1").path, [env.robot.position])

    def test_eos_is_not_success_and_sequence_stops(self):
        env = fixture()
        results = execute_sequence(env, [Action("EOS"), Action("MOVE", "o1")])
        self.assertEqual(len(results), 1)
        self.assertTrue(env.terminated)
        self.assertIsNone(env.objects["o1"].container_id)
        self.fail(env, "RETURN", None, "SEQUENCE_TERMINATED")
        env = fixture()
        results = execute_sequence(env, [Action("GRASP", "o1"), Action("MOVE", "o1")])
        self.assertEqual(len(results), 1)
        self.assertEqual(env.robot.position, (0, 0))

    def test_regrasp_and_capacity_two(self):
        env = fixture()
        env.containers["c1"].capacity = 2
        self.deliver(env)
        self.deliver(env, "o2", "c1")
        self.assertTrue(env.containers["c1"].full)
        self.perform(env, "GRASP", "o1")
        self.assertEqual(env.containers["c1"].object_ids, ["o2"])
        self.assertIsNone(env.objects["o1"].container_id)
        self.assertFalse(env.containers["c1"].full)

    def test_invalid_initial_states(self):
        with self.assertRaises(ValueError):
            GridEnvironment(3, 3, Robot((0, 0), (0, 0)),
                            [Object("x", "red", "cube", (0, 0))], [])
        with self.assertRaises(ValueError):
            GridEnvironment(3, 3, Robot((0, 0), (0, 0)),
                            [Object("x", "red", "cube", (1, 1))], [Container("x", "blue", (2, 2))])

    def test_random_transport_tasks(self):
        for seed in range(30):
            env = GridEnvironment.random(seed=seed)
            for oid, cid in zip(env.objects, env.containers):
                self.deliver(env, oid, cid)
            self.perform(env, "RETURN")
            self.assertEqual(env.robot.position, env.robot.initial_position)

    def test_unreachable_return(self):
        env = GridEnvironment(5, 3, Robot((4, 0), (0, 0)), [], [], [(2, y) for y in range(3)])
        self.fail(env, "RETURN", None, "UNREACHABLE_TARGET")

    def test_release_uses_explicit_container_and_snapshot_is_detached(self):
        env = GridEnvironment(4, 4, Robot((0, 0), (0, 0)),
            [Object("o", "red", "sphere", (1, 0))],
            [Container("a", "blue", (2, 1)), Container("b", "green", (1, 2))])
        self.perform(env, "GRASP", "o")
        self.perform(env, "MOVE", "b")
        self.perform(env, "RELEASE")
        self.assertEqual(env.containers["b"].object_ids, ["o"])
        self.assertEqual(env.containers["a"].object_ids, [])
        state = env.snapshot()
        state["containers"][1]["object_ids"].clear()
        self.assertEqual(env.containers["b"].object_ids, ["o"])


if __name__ == "__main__":
    unittest.main()
