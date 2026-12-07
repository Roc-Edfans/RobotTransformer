"""根据划分规则采样子任务、指代和消歧条件，构造可执行的 Task。"""
from copy import deepcopy
from dataclasses import asdict, replace
from .task import OBJECT_MODES, CONTAINER_MODES, Selector, Subtask, Task, TaskError
from .referent_resolver import candidates, resolve
from .expert_planner import execute_subtask

GEOMETRIC = ("nearest", "farthest", "leftmost", "rightmost", "topmost", "bottommost")


def disambiguate(env, selector, rng, forbidden=()):
    original = candidates(env, selector)
    if not original:
        raise TaskError("NO_REFERENT")
    if len(original) == 1:
        return selector, "none"
    wanted = rng.choice(original)
    original_ids = {e.id for e in original}
    current = selector
    strategies = []
    additions = [("color", wanted.color)]
    if selector.kind == "object":
        additions.append(("shape", wanted.shape))
    else:
        additions.append(("occupied", wanted.occupied))
    for field, value in additions:
        if getattr(current, field) is not None:
            continue
        trial = replace(current, **{field: value})
        matches = candidates(env, trial)
        if matches and {e.id for e in matches} <= original_ids:
            current = trial
            strategies.append("state" if field == "occupied" else "attribute")
            if len(matches) == 1:
                return current, "+".join(sorted(set(strategies)))
    if current.mode not in GEOMETRIC and not current.reference and current.mode != "nearest_empty":
        modes = [m for m in GEOMETRIC if m not in forbidden]
        rng.shuffle(modes)
        for mode in modes:
            trial = replace(current, mode=mode)
            matches = candidates(env, trial)
            if len(matches) == 1 and matches[0].id in original_ids:
                return trial, "+".join(sorted(set(strategies+["geometry"])))
    trial = replace(current, position=wanted.position)
    matches = candidates(env, trial)
    if len(matches) != 1 or matches[0].id not in original_ids:
        raise TaskError("AMBIGUOUS_REFERENT")
    return trial, "+".join(sorted(set(strategies+["coordinate"])))


def make_selector(env, kind, mode, rng, records=None, forbidden=(), role="target"):
    pool = list((env.objects if kind == "object" else env.containers).values())
    if not pool:
        raise TaskError("NO_ENTITIES")
    entity = rng.choice(pool)
    kwargs = {}
    if mode in {"color", "color_shape", "color_empty"} or rng.random() < 0.35:
        kwargs["color"] = entity.color
    if kind == "object" and (mode in {"shape", "color_shape"} or rng.random() < 0.35):
        kwargs["shape"] = entity.shape
    if kind == "container" and mode not in {"empty", "color_empty", "nearest_empty"} and rng.random() < 0.25:
        kwargs["occupied"] = entity.occupied
    if mode == "coordinate":
        kwargs["position"] = entity.position
    if mode.startswith("relative_"):
        ref_mode = rng.choices(["color_shape", "shape", "nearest", "leftmost", "coordinate"], [4, 2, 2, 1, 1])[0]
        kwargs["reference"] = make_selector(env, "object", ref_mode, rng, records, role="reference")
    base = Selector(kind, mode, **kwargs)
    selector, strategy = disambiguate(env, base, rng, forbidden)
    if records is not None:
        records.append({"role": role, "original": asdict(base), "final": asdict(selector), "strategy": strategy})
    return selector


def generate_task(initial_env, rng, config, split, metadata=None):
    """从初始场景逐个采样与执行子任务，最终返回满足该 split 规则的 Task。"""
    env = deepcopy(initial_env)
    lengths = config["length_test_lengths"] if split == "test_length" else config["subtask_lengths"]
    length = rng.choice(lengths) if split == "test_length" else rng.choices(lengths, config["subtask_length_weights"])[0]
    reserved = [tuple(p) for p in config["heldout_combinations"]]
    forced = rng.choice(reserved) if split == "test_composition" else None
    subtasks, records, failures = [], [], {}
    for index in range(length):
        operations = ["MOVE"]
        if env.robot.holding is None:
            operations.append("GRASP")
            if any(not c.occupied for c in env.containers.values()):
                operations.append("PICK_AND_PLACE")
        if env.robot.position != env.robot.initial_position:
            operations.append("RETURN")
        chosen = forced[0] if forced and index == 0 else rng.choices(operations, [config["operation_weights"][o] for o in operations])[0]
        if chosen not in operations:
            raise TaskError("FORCED_OPERATION_INFEASIBLE")
        for attempt in range(config.get("selector_attempts", 30)):
            local_records = []
            try:
                if chosen == "RETURN":
                    subtask = Subtask(chosen)
                else:
                    kind = "container" if chosen == "MOVE" and rng.random() < 0.3 else "object"
                    forbidden = [m for op, m in reserved if op == chosen]
                    modes = [m for m in (OBJECT_MODES if kind == "object" else CONTAINER_MODES) if m not in forbidden]
                    mode = forced[1] if forced and index == 0 else rng.choice(modes)
                    if forced and index == 0:
                        kind = "object"
                    target = make_selector(env, kind, mode, rng, local_records,
                                           forbidden=() if forced and index == 0 else forbidden)
                    if resolve(env, target) == env.robot.holding:
                        raise TaskError("HELD_TARGET")
                    destination = None
                    if chosen == "PICK_AND_PLACE":
                        destination = make_selector(env, "container", rng.choice(("empty", "color_empty", "nearest_empty")), rng, local_records, role="destination")
                    subtask = Subtask(chosen, target, destination)
                    if (chosen, target.mode) in reserved and not (forced and index == 0):
                        raise TaskError("HELDOUT_COMBINATION")
                trial = deepcopy(env)
                execute_subtask(trial, subtask)
                env = trial
                subtasks.append(subtask)
                records.extend(dict(r, subtask_index=index) for r in local_records)
                break
            except TaskError as error:
                failures[error.reason] = failures.get(error.reason, 0)+1
        else:
            raise TaskError("SUBTASK_CANDIDATES_EXHAUSTED")
    if metadata is not None:
        metadata.update(disambiguation=records, rejected_selector_proposals=failures)
    return Task(tuple(subtasks))


def difficulty(task, initial, boundaries, pre_states, generation=None):
    tags = set()
    selectors = [s for t in task.subtasks for s in (t.target, t.destination) if s]
    for s in selectors:
        if s.color or s.shape:
            tags.add("attribute")
        if s.mode in GEOMETRIC or s.position is not None or s.mode == "nearest_empty":
            tags.add("spatial")
        if s.reference:
            tags.add("relational")
        if s.occupied is not None:
            tags.add("state_dependent")
    objects, boxes = initial["objects"], initial["containers"]
    duplicate = any(len({e[field] for e in entities}) < len(entities)
                    for entities, field in ((objects, "color"), (objects, "shape"), (boxes, "color")))
    dynamic = any(b["subtask_index"] > 0 and pre_states[b["action_start"]] != initial
                  and any(s and (s.mode in GEOMETRIC or s.reference or s.occupied is not None or s.position is not None or s.mode == "nearest_empty")
                          for s in (task.subtasks[b["subtask_index"]].target, task.subtasks[b["subtask_index"]].destination)) for b in boundaries)
    return {"reasoning": sorted(tags), "length": "single" if len(task.subtasks) == 1 else "short" if len(task.subtasks) <= 3 else "long",
            "duplicate_attributes": duplicate, "has_coordinate": any(s.position is not None or s.reference and s.reference.position is not None for s in selectors),
            "coordinate_disambiguation": any("coordinate" in r["strategy"] for r in (generation or {}).get("disambiguation", [])),
            "container_state_reasoning": "state_dependent" in tags, "dynamic_reference": dynamic}
