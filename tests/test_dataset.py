"""Stage-2 semantic tests: deterministic generation, independent replay and negative controls."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import random
import tempfile
import unittest
from environment import GridEnvironment, Action, execute
from environment.entities import Object, Container, Robot
from dataset.task import Task, Subtask, Selector, TaskError, OBJECT_MODES, CONTAINER_MODES
from dataset.state_codec import observation, restore_state, state_hash, model_input, dynamic_state, state_before_action, feedback_input
from dataset.counterfactual import make_pair, apply_changes
from dataset.referent_resolver import resolve, candidates
from dataset.expert_planner import plan
from dataset.task_evaluator import evaluate
from dataset.language_generator import generate_language, parse_instruction, describe, parse_description, PATTERNS
from dataset.task_generator import generate_task, make_selector, disambiguate
from dataset.split_manager import load_config, combinations, families_for
from dataset.analyze_dataset import audit, read_samples


def scene():
    return GridEnvironment(8, 8, Robot((0, 0), (0, 0)), [
        Object("a", "red", "cube", (2, 1)), Object("b", "red", "sphere", (2, 5)),
        Object("c", "blue", "cube", (5, 3)), Object("d", "green", "cylinder", (6, 6))],
        [Container("u", "yellow", (6, 1)), Container("v", "yellow", (4, 6))])


def obj(x, y):
    return Selector("object", "coordinate", position=(x, y))


def box(x, y):
    return Selector("container", "coordinate", position=(x, y))


def transport(target=None, destination=None):
    return Subtask("PICK_AND_PLACE", target or obj(2, 1), destination or box(6, 1))


class DatasetTests(unittest.TestCase):
    def test_task_json_roundtrip_and_validation(self):
        task = Task((transport(), Subtask("RETURN")))
        self.assertEqual(Task.from_dict(json.loads(json.dumps(task.to_dict()))), task)
        for build in (lambda: Selector("object", "color"), lambda: Selector("container", "shape", shape="cube"),
                      lambda: Selector("object", "nearest", occupied=True), lambda: Subtask("GRASP", box(1, 1)),
                      lambda: Task((), "initial", "manhattan")):
            with self.assertRaises(TaskError):
                build()

    def test_duplicate_attributes_require_explicit_disambiguation(self):
        env = scene()
        selectors = [Selector("object", "color", color="red"), Selector("object", "shape", shape="cube"),
                     Selector("container", "color", color="yellow"), Selector("container", "empty"),
                     Selector("container", "color_empty", color="yellow")]
        for selector in selectors:
            with self.assertRaisesRegex(TaskError, "AMBIGUOUS"):
                resolve(env, selector)
        self.assertEqual(resolve(env, Selector("object", "color", color="red", position=(2, 5))), "b")
        fixed = make_selector(env, "container", "color_empty", random.Random(1))
        self.assertEqual(len(candidates(env, fixed)), 1)
        self.assertNotIn("container_", describe(fixed))
        self.assertEqual(parse_description(describe(fixed)), fixed)

    def test_euclidean_ties_and_not_manhattan(self):
        env = GridEnvironment(7, 7, Robot((0, 0), (0, 0)), [
            Object("a", "red", "cube", (2, 2)), Object("b", "blue", "sphere", (3, 0))], [])
        self.assertEqual(resolve(env, Selector("object", "nearest")), "a")  # sqrt(8)<3 but 4>3.
        env = GridEnvironment(5, 5, Robot((0, 0), (0, 0)), [
            Object("a", "red", "cube", (2, 0)), Object("b", "blue", "sphere", (0, 2))], [])
        for mode in ("nearest", "farthest"):
            with self.assertRaisesRegex(TaskError, "AMBIGUOUS"):
                resolve(env, Selector("object", mode))
            self.assertEqual(resolve(env, Selector("object", mode, position=(0, 2))), "b")

    def test_directions_extremes_and_boundaries(self):
        env = scene()
        ref = obj(5, 3)
        with self.assertRaisesRegex(TaskError, "AMBIGUOUS"):
            resolve(env, Selector("object", "relative_left", reference=ref))
        self.assertEqual(resolve(env, Selector("object", "relative_left", reference=ref, position=(2, 1))), "a")
        for mode, expected in (("relative_right", "d"), ("relative_up", "d"), ("relative_down", "a")):
            self.assertEqual(resolve(env, Selector("object", mode, reference=ref)), expected)
        self.assertEqual(resolve(env, Selector("object", "rightmost")), "d")
        self.assertEqual(resolve(env, Selector("object", "topmost")), "d")
        self.assertEqual(resolve(env, Selector("object", "bottommost")), "a")
        with self.assertRaisesRegex(TaskError, "AMBIGUOUS"):
            resolve(env, Selector("object", "leftmost"))
        for coord in ((-1, 0), (8, 7), (0, 0)):
            with self.assertRaisesRegex(TaskError, "NO_REFERENT"):
                resolve(env, obj(*coord))
        edge = GridEnvironment(3, 3, Robot((1, 1), (1, 1)),
            [Object("edge", "red", "cube", (0, 0)), Object("top", "blue", "sphere", (2, 2))], [])
        self.assertEqual(resolve(edge, obj(0, 0)), "edge")
        self.assertEqual(resolve(edge, obj(2, 2)), "top")
        with self.assertRaisesRegex(TaskError, "NO_REFERENT"):
            resolve(edge, Selector("object", "relative_left", reference=obj(0, 0)))

    def test_relative_axes_strict_and_reference_excluded(self):
        env = GridEnvironment(6, 6, Robot((0, 0), (0, 0)),
            [Object("r", "red", "cube", (3, 3)), Object("up", "blue", "cube", (3, 4)),
             Object("left", "green", "cube", (1, 5))], [])
        self.assertEqual(resolve(env, Selector("object", "relative_left", reference=obj(3, 3))), "left")
        self.assertEqual(resolve(env, Selector("object", "relative_up", reference=obj(3, 3))), "up")

    def test_empty_means_zero_not_available_capacity(self):
        env = scene()
        env.containers["u"].capacity = 2
        actions, _ = plan(env, Task((transport(),)))
        for action in actions[:-1]:
            self.assertTrue(execute(env, Action(**action)).success)
        self.assertFalse(env.containers["u"].full)
        self.assertEqual(resolve(env, Selector("container", "empty")), "v")

    def test_expert_basic_and_compound_tasks(self):
        env = scene()
        for task in (Task((Subtask("MOVE", obj(2, 1)),)), Task((Subtask("GRASP", obj(2, 1)),)),
                     Task((transport(),)), Task((Subtask("RETURN"),)),
                     Task((transport(), transport(obj(2, 5), box(4, 6)), Subtask("RETURN")))):
            initial = observation(env)
            actions, metadata = plan(env, task)
            self.assertEqual(actions[-1], {"name": "EOS", "entity_id": None})
            self.assertEqual(sum(a["name"] == "EOS" for a in actions), 1)
            result = evaluate(initial, task, actions)
            self.assertTrue(result.success, result.reason)
            self.assertEqual(result.boundaries, metadata["subtasks"])
            self.assertEqual(initial, observation(env))

    def test_transport_freezes_both_targets_before_grasp(self):
        env = scene()
        task = Task((transport(obj(2, 5), Selector("container", "nearest_empty")),))
        actions, metadata = plan(env, task)
        self.assertEqual(metadata["subtasks"][0]["resolved"]["destination"], "u")
        for action in actions[:2]:
            execute(env, Action(**action))
        self.assertEqual(resolve(env, Selector("container", "nearest_empty")), "v")
        self.assertEqual(actions[2]["entity_id"], "u")
        self.assertTrue(evaluate(observation(scene()), task, actions).success)

    def test_dynamic_referents_at_subtask_start(self):
        env = scene()
        task = Task((Subtask("MOVE", obj(6, 6)), Subtask("GRASP", Selector("object", "nearest"))))
        actions, metadata = plan(env, task)
        self.assertEqual(resolve(env, Selector("object", "nearest")), "a")
        self.assertEqual(metadata["subtasks"][1]["resolved"]["target"], "d")
        self.assertTrue(evaluate(observation(env), task, actions).success)
        task = Task((transport(), Subtask("GRASP", obj(6, 1))))
        actions, metadata = plan(env, task)
        result = evaluate(observation(env), task, actions)
        self.assertTrue(result.success, result.reason)
        self.assertEqual(result.final_state["robot"]["holding"], "a")
        self.assertEqual(result.final_state["containers"][0]["object_ids"], [])

    def test_expert_rejects_unexecutable_and_full_container(self):
        env = scene()
        with self.assertRaisesRegex(TaskError, "CONTAINER_FULL"):
            plan(env, Task((transport(), transport(obj(2, 5), box(6, 1)))))
        with self.assertRaisesRegex(TaskError, "ALREADY_HOLDING"):
            plan(env, Task((Subtask("GRASP", obj(2, 1)), Subtask("GRASP", obj(2, 5)))))
        env = GridEnvironment(5, 5, Robot((0, 0), (0, 0)),
            [Object("x", "red", "cube", (4, 4))], [], [(2, y) for y in range(5)])
        with self.assertRaisesRegex(TaskError, "UNREACHABLE"):
            plan(env, Task((Subtask("MOVE", obj(4, 4)),)))

    def test_state_json_roundtrips_all_execution_states(self):
        env = scene()
        actions, _ = plan(env, Task((transport(), Subtask("RETURN"))))
        for action in [None] + actions:
            if action:
                execute(env, Action(**action))
            encoded = json.loads(json.dumps(env.snapshot()))
            restored = restore_state(encoded)
            self.assertEqual(restored.snapshot(), env.snapshot())
            self.assertEqual(restore_state(observation(scene())).snapshot(), scene().snapshot())

    def test_language_all_selectors_families_and_variants(self):
        env = scene()
        selectors = []
        for kind, modes in (("object", OBJECT_MODES), ("container", CONTAINER_MODES)):
            for mode in modes:
                for attempt in range(50):
                    try:
                        s = make_selector(env, kind, mode, random.Random(attempt))
                        selectors.append(s)
                        break
                    except TaskError:
                        pass
                else:
                    self.fail(f"No selector test for {kind}/{mode}")
        for selector in selectors:
            for variant in (0, 1):
                self.assertEqual(parse_description(describe(selector, variant)), selector)
            operation = "GRASP" if selector.kind == "object" else "MOVE"
            for family in PATTERNS:
                for seed in range(8):
                    task = Task((Subtask(operation, selector),))
                    language = generate_language(task, random.Random(seed), [family])
                    self.assertEqual(parse_instruction(language.instruction), task)
                    self.assertNotIn("object_", language.instruction)
        for family in PATTERNS:
            task = Task((transport(), Subtask("RETURN")))
            for seed in range(8):
                self.assertEqual(parse_instruction(generate_language(task, random.Random(seed), [family]).instruction), task)

    def test_language_hand_written_semantics_and_tampering(self):
        task = Task((Subtask("GRASP", Selector("object", "color_shape", "red", "cube")),))
        language = generate_language(task, random.Random(2), ["direct"])
        self.assertIn("red cube", language.instruction)
        self.assertNotEqual(parse_instruction(language.instruction.replace("red", "blue")), task)
        self.assertNotEqual(parse_description("the farthest object"), Selector("object", "nearest"))

    def test_generation_reproducibility_and_no_source_mutation(self):
        config = load_config()
        found = 0
        for seed in range(40):
            env = GridEnvironment.random(seed=seed)
            before = env.snapshot()
            try:
                first = generate_task(env, random.Random(seed), config, "train")
            except TaskError as error:
                with self.assertRaisesRegex(TaskError, error.reason):
                    generate_task(env, random.Random(seed), config, "train")
            else:
                second = generate_task(env, random.Random(seed), config, "train")
                self.assertEqual(first, second)
                self.assertEqual(generate_language(first, random.Random(seed), ["direct"]),
                                 generate_language(second, random.Random(seed), ["direct"]))
                self.assertFalse(combinations(first) & {tuple(x) for x in config["heldout_combinations"]})
                found += 1
            self.assertEqual(before, env.snapshot())
        self.assertGreater(found, 10)

    def test_evaluator_accepts_semantic_alternatives(self):
        env, task = scene(), Task((transport(),))
        actions, _ = plan(env, task)
        alternative = [{"name": "MOVE", "entity_id": "c"}] + actions
        self.assertTrue(evaluate(observation(env), task, alternative).success)
        # Two adjacent targets share an interaction cell: different MOVE ID can satisfy the same goal.
        env = GridEnvironment(4, 4, Robot((0, 1), (0, 1)),
            [Object("a", "red", "cube", (1, 0)), Object("b", "blue", "sphere", (0, 2))], [])
        task = Task((Subtask("MOVE", obj(0, 2)),))
        # Return at the current starting cell is a legal alternative to MOVE(b).
        self.assertTrue(evaluate(observation(env), task, [asdict(Action("RETURN")), asdict(Action("EOS"))]).success)

    def test_evaluator_rejects_illegal_wrong_object_container_and_early_eos(self):
        env, task = scene(), Task((transport(),))
        correct, _ = plan(env, task)
        bad_sequences = [[asdict(Action("GRASP", "a")), asdict(Action("EOS"))], [asdict(Action("EOS"))], correct[:-2]+[asdict(Action("EOS"))]]
        wrong_object, _ = plan(env, Task((transport(obj(2, 5)),)))
        wrong_container, _ = plan(env, Task((transport(destination=box(4, 6)),)))
        for actions in bad_sequences + [wrong_object, wrong_container, correct[:-1], correct+[asdict(Action("RETURN"))]]:
            result = evaluate(observation(env), task, actions)
            self.assertFalse(result.success, actions)

    def test_evaluator_rejects_missing_and_out_of_order_subtasks(self):
        env = scene()
        a, b = transport(), transport(obj(2, 5), box(4, 6))
        task = Task((a, b, Subtask("RETURN")))
        missing, _ = plan(env, Task((a, Subtask("RETURN"))))
        reversed_actions, _ = plan(env, Task((b, a, Subtask("RETURN"))))
        for actions in (missing, reversed_actions):
            self.assertFalse(evaluate(observation(env), task, actions).success)
        move_task = Task((Subtask("MOVE", obj(2, 1)), Subtask("GRASP", obj(2, 5))))
        out_of_order, _ = plan(env, Task((Subtask("GRASP", obj(2, 5)),)))
        self.assertFalse(evaluate(observation(env), move_task, out_of_order).success)

    def test_evaluator_checks_final_position(self):
        env, task = scene(), Task((transport(), Subtask("RETURN")))
        actions, _ = plan(env, task)
        actions = actions[:-1] + [asdict(Action("MOVE", "c")), asdict(Action("EOS"))]
        self.assertEqual(evaluate(observation(env), task, actions).reason, "FINAL_GOAL_MISMATCH")

    def test_grasp_then_return_preserves_holding(self):
        env = scene()
        task = Task((Subtask("GRASP", obj(2, 1)), Subtask("RETURN")))
        actions, _ = plan(env, task)
        result = evaluate(observation(env), task, actions)
        self.assertTrue(result.success)
        self.assertEqual(result.final_state["robot"]["holding"], "a")
        self.assertEqual(result.final_state["robot"]["position"], (0, 0))

    def test_capacity_exhaustion_is_not_silently_repaired(self):
        env = scene()
        task = Task((transport(), transport(obj(2, 5), box(4, 6)),
                     transport(obj(5, 3), Selector("container", "empty"))))
        before = env.snapshot()
        with self.assertRaisesRegex(TaskError, "NO_REFERENT"):
            plan(env, task)
        self.assertEqual(before, env.snapshot())

    def test_model_input_whitelist_and_hash_canonicalization(self):
        initial = observation(scene())
        sample = {"instruction": "Return home.", "initial_state": initial, "task": "secret", "expert_metadata": "secret"}
        inputs = model_input(sample)
        self.assertEqual(set(inputs), {"instruction", "initial_state"})
        self.assertNotIn("trajectory", inputs["initial_state"])
        inputs["initial_state"]["objects"].clear()
        self.assertTrue(initial["objects"])
        other = deepcopy(initial)
        other["objects"].reverse()
        self.assertEqual(state_hash(initial), state_hash(other))

    def test_language_holdout_uses_postposed_syntax(self):
        config = load_config()
        self.assertEqual(families_for(config, "test_language"), ["postposed"])
        self.assertEqual(families_for(config, "train"), ["direct", "polite"])
        self.assertNotIn("postposed", families_for(config, "test_id"))

    def test_split_config_rejects_seed_overlap(self):
        config = load_config()
        config["splits"]["validation"]["seed_start"] = config["splits"]["train"]["seed_start"]
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_config(path)


class FullDatasetTests(unittest.TestCase):
    @unittest.skipUnless(Path("data/train.jsonl").exists(), "Generate formal JSONL before full audit")
    def test_language_holdout_records_use_postposed_syntax(self):
        config = load_config()
        for row in read_samples("data", config):
            if row["split"] == "test_language":
                self.assertEqual(set(row["template_family_ids"]), {"postposed"})
                self.assertTrue(row["instruction"].endswith(", please."))
            else:
                self.assertNotIn("postposed", row["template_family_ids"])

    @unittest.skipUnless(Path("data/train.jsonl").exists(), "Generate formal JSONL before full audit")
    def test_all_3800_samples_and_leakage(self):
        config = load_config()
        samples = list(read_samples("data", config))
        result = audit(samples, config)
        self.assertEqual(result["replay_total"], 3800)
        self.assertEqual(result["replay_successes"], 3800)
        self.assertEqual(result["cross_split_environment_leaks"], 0)

    @unittest.skipUnless(Path("data/train.jsonl").exists(), "Generate formal JSONL first")
    def test_audit_rejects_leakage_and_corrupted_labels(self):
        config = load_config()
        # Errors below are at the start of the scan; no extra full replay is needed.
        rows = list(read_samples("data", config))[:2]
        duplicate = [rows[0], deepcopy(rows[0])]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(duplicate, config)
        corrupt = deepcopy(rows[0])
        corrupt["initial_state"]["resolved_target"] = "a"
        with self.assertRaisesRegex(ValueError, "leakage"):
            audit([corrupt], config)
        corrupt = deepcopy(rows[0])
        corrupt["template_family_ids"][0] = "postposed"
        with self.assertRaisesRegex(ValueError, "Language split"):
            audit([corrupt], config)
        corrupt = deepcopy(rows[0])
        corrupt["actions"] = [asdict(Action("EOS"))]
        corrupt["action_states"] = corrupt["action_states"][:1]
        with self.assertRaisesRegex(ValueError, "Invalid label"):
            audit([corrupt], config)


def occupied_scene():
    initial = observation(scene())
    initial["objects"][2].update(position=[6, 1], container_id="u")
    initial["containers"][0].update(object_ids=["c"], occupied=True)
    return restore_state(initial)


class ExtendedDatasetTests(unittest.TestCase):
    def test_occupancy_invariants_reproducibility_and_counts(self):
        patterns = set()
        for seed in range(50):
            env = GridEnvironment.random(seed=seed, initial_occupancy_prob=0.5)
            env.validate()
            self.assertEqual(env.snapshot(), GridEnvironment.random(seed=seed, initial_occupancy_prob=0.5).snapshot())
            self.assertIsNone(env.robot.holding)
            contents = [oid for c in env.containers.values() for oid in c.object_ids]
            self.assertEqual(len(contents), len(set(contents)))
            self.assertTrue(set(contents) <= set(env.objects))
            self.assertTrue(all(env.objects[oid].position == c.position for c in env.containers.values() for oid in c.object_ids))
            patterns.add(sum(c.occupied for c in env.containers.values()))
        self.assertIn(0, patterns)
        self.assertGreater(len(patterns), 2)
        all_empty = GridEnvironment.random(initial_occupancy_prob=0)
        self.assertTrue(all(not c.occupied for c in all_empty.containers.values()))
        all_full = GridEnvironment.random(object_count=6, container_count=4, initial_occupancy_prob=1)
        self.assertEqual(sum(c.occupied for c in all_full.containers.values()), 4)

    def test_layouts_legal_reachable_and_distribution(self):
        gaps = {layout: [] for layout in ("uniform", "clustered", "separated")}
        for layout in gaps:
            for seed in range(25):
                env = GridEnvironment.random(seed=seed, layout=layout, initial_occupancy_prob=0)
                env.validate()
                self.assertEqual(env.snapshot(), GridEnvironment.random(seed=seed, layout=layout).snapshot())
                self.assertTrue(all(env.plan_to_entity(e) is not None for e in [*env.objects, *env.containers]))
                object_x = sum(o.position[0] for o in env.objects.values())/len(env.objects)
                box_x = sum(c.position[0] for c in env.containers.values())/len(env.containers)
                gaps[layout].append(abs(object_x-box_x))
        self.assertGreater(sum(gaps["separated"]), sum(gaps["uniform"]))
        for kwargs in ({"initial_occupancy_prob": -0.1}, {"initial_occupancy_prob": 1.1}, {"layout": "unknown"}):
            with self.assertRaises(ValueError):
                GridEnvironment.random(**kwargs)

    def test_combined_predicates_filter_before_ranking(self):
        env = scene()
        self.assertEqual(resolve(env, Selector("object", "leftmost", color="red", shape="sphere")), "b")
        self.assertEqual(resolve(env, Selector("object", "farthest", shape="cube")), "c")
        self.assertEqual(resolve(env, Selector("object", "nearest", color="blue")), "c")
        self.assertEqual(resolve(env, Selector("object", "relative_left", color="red", shape="cube", reference=obj(5, 3))), "a")
        env = occupied_scene()
        self.assertEqual(resolve(env, Selector("container", "nearest", color="yellow", occupied=False)), "v")
        self.assertEqual(resolve(env, Selector("container", "nearest", color="yellow", occupied=True)), "u")

    def test_occupied_nearest_and_regrasp(self):
        env = occupied_scene()
        self.assertEqual(resolve(env, Selector("container", "nearest")), "u")
        self.assertEqual(resolve(env, Selector("container", "nearest_empty")), "v")
        task = Task((Subtask("GRASP", Selector("object", "color", color="blue")), Subtask("RETURN")))
        actions, _ = plan(env, task)
        result = evaluate(observation(env), task, actions)
        self.assertTrue(result.success)
        self.assertEqual(result.final_state["robot"]["holding"], "c")
        self.assertEqual(result.final_state["containers"][0]["object_ids"], [])

    def test_disambiguation_prefers_attributes_and_preserves_tied_rank(self):
        env = scene()
        s, strategy = disambiguate(env, Selector("object", "color", color="red"), random.Random(0))
        self.assertIsNone(s.position)
        self.assertEqual(strategy, "attribute")
        tied = Selector("object", "leftmost")
        original_ids = {e.id for e in candidates(env, tied)}
        for seed in range(10):
            final, _ = disambiguate(env, tied, random.Random(seed))
            self.assertIn(resolve(env, final), original_ids)
        empty, strategy = disambiguate(occupied_scene(), Selector("container", "color", color="yellow"), random.Random(2))
        self.assertIn("state", strategy)
        self.assertIsNone(empty.position)

    def test_reference_attributes_and_depth_limit(self):
        env = scene()
        ref = Selector("object", "color_shape", color="blue", shape="cube")
        s = Selector("object", "relative_left", color="red", shape="cube", reference=ref)
        self.assertEqual(resolve(env, s), "a")
        self.assertEqual(parse_description("the closest red cube to the left of the blue cube"), s)
        with self.assertRaisesRegex(TaskError, "DEPTH"):
            Selector("object", "relative_up", reference=s)

    def test_english_examples_roundtrip_and_compactness(self):
        cases = ["Move to the red cube.", "Pick up the leftmost blue sphere.",
                 "Put the farthest cylinder into the nearest empty purple box.",
                 "Pick up the sphere at (3, 5).", "Move to the closest object above the red cube.",
                 "Pick up the red cube, then return home.", "Put the red cube into the blue box, please."]
        for text in cases:
            task = parse_instruction(text)
            result = generate_language(task, random.Random(0), ["direct"])
            self.assertEqual(parse_instruction(result.instruction), task)
            self.assertTrue(result.instruction.isascii())
            self.assertNotIn("subtask", result.instruction)
        self.assertNotEqual(parse_instruction(cases[0]), parse_instruction(cases[0].replace("red", "blue")))

    def test_grasp_move_return_and_position_sync(self):
        env = scene()
        task = Task((Subtask("GRASP", obj(2, 1)), Subtask("MOVE", box(4, 6)), Subtask("RETURN")))
        states = []
        actions, _ = plan(env, task, states)
        result = evaluate(observation(env), task, actions)
        self.assertTrue(result.success)
        self.assertEqual(result.final_state["robot"]["holding"], "a")
        for state in states[2:]:
            held = next(o for o in state["objects"] if o["id"] == "a")
            self.assertEqual(held["position"], state["robot"]["position"])

    def test_pre_action_states_are_not_post_action_states(self):
        env, states = scene(), []
        actions, _ = plan(env, Task((transport(),)), states)
        sample = {"initial_state": observation(env), "action_states": [dynamic_state(s) for s in states]}
        self.assertEqual(state_before_action(sample, 0), sample["initial_state"])
        self.assertIsNone(state_before_action(sample, 1)["robot"]["holding"])
        self.assertEqual(state_before_action(sample, 2)["robot"]["holding"], "a")
        self.assertEqual(state_before_action(sample, 3)["robot"]["holding"], "a")
        self.assertIsNone(state_before_action(sample, 4)["robot"]["holding"])
        self.assertEqual(len(actions), len(states))
        for state in states:
            self.assertNotIn("trajectory", state)
            self.assertNotIn("current_action", state)

    def test_counterfactual_pairs_answers_and_minimal_changes(self):
        for kind in ("position", "color", "occupancy", "language"):
            pair = make_pair(occupied_scene() if kind == "occupancy" else scene(), kind, random.Random(5))
            actions = [plan(env, task)[0] for env, task, _ in pair]
            self.assertNotEqual(actions[0], actions[1])
            for (env, task, _), act in zip(pair, actions):
                self.assertTrue(evaluate(observation(env), task, act).success)
            if kind != "language":
                self.assertEqual(pair[0][1], pair[1][1])
                self.assertEqual(len(pair[1][2]), 4 if kind == "occupancy" else 2)
                other = apply_changes(observation(pair[0][0]), pair[1][2])
                self.assertEqual(observation(other), observation(pair[1][0]))
            else:
                self.assertEqual(observation(pair[0][0]), observation(pair[1][0]))
                self.assertNotEqual(pair[0][1], pair[1][1])

    def test_color_and_occupancy_interventions_preserve_other_factors(self):
        for kind, source in (("color", scene()), ("occupancy", occupied_scene())):
            pair = make_pair(source, kind, random.Random(5))
            a, task, _ = pair[0]
            b, other_task, changes = pair[1]
            self.assertEqual(task, other_task)
            before, after = observation(a), observation(b)
            self.assertEqual(before["robot"], after["robot"])
            self.assertEqual(before["obstacles"], after["obstacles"])
            if kind == "color":
                self.assertEqual(before["containers"], after["containers"])
                for x, y in zip(before["objects"], after["objects"]):
                    self.assertEqual({k: v for k, v in x.items() if k != "color"}, {k: v for k, v in y.items() if k != "color"})
                self.assertNotEqual(resolve(a, task.subtasks[0].target), resolve(b, task.subtasks[0].target))
            else:
                self.assertEqual(resolve(a, task.subtasks[0].target), resolve(b, task.subtasks[0].target))
                self.assertNotEqual(resolve(a, task.subtasks[0].destination), resolve(b, task.subtasks[0].destination))
                self.assertEqual(sum(c.occupied for c in a.containers.values()), sum(c.occupied for c in b.containers.values()))
                with self.assertRaises(ValueError):
                    apply_changes(before, changes[:2])  # Missing membership transfer must fail.
            first_actions, _ = plan(a, task)
            self.assertFalse(evaluate(after, task, first_actions).success)
            with self.assertRaises(ValueError):
                apply_changes(before, changes + changes[:1])

    def test_natural_templates_and_unambiguous_transport(self):
        for text in ("Home, return.", "The green cube, pick up.", "To the closest green cylinder, please go."):
            with self.assertRaises(TaskError):
                parse_instruction(text)
        text = "Place the closest yellow object below the closest object into the empty green box."
        task = parse_instruction(text)
        self.assertEqual(task.subtasks[0].target.mode, "relative_down")
        self.assertEqual(task.subtasks[0].target.reference.mode, "nearest")
        self.assertEqual(task.subtasks[0].destination.color, "green")
        for family in PATTERNS:
            for seed in range(10):
                instruction = generate_language(task, random.Random(seed), [family]).instruction
                self.assertIn(" into ", instruction)
                self.assertEqual(parse_instruction(instruction), task)

    def test_wrong_occupied_container_and_midtask_reselection_rejected(self):
        env = occupied_scene()
        task = Task((transport(destination=Selector("container", "nearest_empty")),))
        actions, _ = plan(env, task)
        bad = deepcopy(actions)
        bad[2]["entity_id"] = "u"
        self.assertFalse(evaluate(observation(env), task, bad).success)
        env = scene()
        task = Task((transport(obj(2, 5), Selector("container", "nearest_empty")),))
        actions, _ = plan(env, task)
        actions[2]["entity_id"] = "v"
        self.assertEqual(evaluate(observation(env), task, actions).reason, "UNEXPECTED_RELEASE")

    def test_strict_input_isolation(self):
        env = scene()
        sample = {"instruction": "Return home.", "initial_state": observation(env),
                  "task": "secret", "expert_metadata": "secret", "pair_id": "secret", "difficulty": "secret", "action_states": ["future"]}
        self.assertEqual(set(model_input(sample)), {"instruction", "initial_state"})
        self.assertEqual(feedback_input(sample["instruction"], env), {"instruction": sample["instruction"], "state": observation(env)})
        execute(env, Action("MOVE", "a"))
        self.assertNotEqual(feedback_input(sample["instruction"], env)["state"], sample["initial_state"])

    def test_state_conditioned_generator_emits_nonterminal_grasp(self):
        config = load_config()
        observed = set()
        for seed in range(60):
            env = GridEnvironment.random(seed=seed, initial_occupancy_prob=0.35)
            task = generate_task(env, random.Random(seed), config, "train")
            for a, b in zip(task.subtasks, task.subtasks[1:]):
                if a.operation == "GRASP":
                    observed.add(b.operation)
            actions, _ = plan(env, task)
            self.assertTrue(evaluate(observation(env), task, actions).success)
        self.assertTrue({"MOVE", "RETURN"} <= observed)

    def test_pair_and_state_corruptions_are_detected(self):
        config = load_config()
        first = next(read_samples("data", config))
        corrupt = deepcopy(first)
        corrupt["action_states"][0] = corrupt["action_states"][1]
        with self.assertRaisesRegex(ValueError, "timing"):
            audit([corrupt], config)
        corrupt = deepcopy(first)
        corrupt["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "group leakage"):
            audit([first, corrupt], config)
        corrupt = deepcopy(first)
        corrupt["environment_metadata"]["layout"] = "separated"
        with self.assertRaisesRegex(ValueError, "Layout"):
            audit([corrupt], config)


if __name__ == "__main__":
    unittest.main()
