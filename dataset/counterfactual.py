"""Four small scene interventions with explicit, replayable physical edits."""
from copy import deepcopy
from dataclasses import replace
from .task import Selector, Subtask, Task, TaskError
from .referent_resolver import resolve, candidates
from .task_generator import disambiguate
from .state_codec import observation, restore_state


def apply_changes(initial, changes):
    state = deepcopy(initial)
    entities = {e["id"]: e for key in ("objects", "containers") for e in state[key]}
    edited = set()
    for change in changes:
        if set(change) != {"entity_id", "field", "before", "after"}:
            raise ValueError("Unsupported counterfactual change")
        eid, field = change["entity_id"], change["field"]
        entity = entities.get(eid)
        allowed = {"position", "color", "container_id"} if entity and "shape" in entity else {"object_ids"}
        if entity is None or field not in allowed or (eid, field) in edited:
            raise ValueError("Unsupported counterfactual field")
        if entity[field] != change["before"] or change["before"] == change["after"]:
            raise ValueError("Counterfactual base mismatch")
        entity[field] = deepcopy(change["after"])
        edited.add((eid, field))
    for box in state["containers"]:
        box["occupied"] = bool(box["object_ids"])
    env = restore_state(state)
    if any(env.plan_to_entity(e) is None for e in entities):
        raise ValueError("Unreachable counterfactual scene")
    return env


def make_pair(env, kind, rng):
    changes, destination, other_selector = [], None, None
    operation = rng.choice(["MOVE", "PICK_AND_PLACE"] if kind == "language" else ["MOVE", "GRASP", "PICK_AND_PLACE"])
    if kind in {"position", "language"}:
        choices = [Selector("object", "nearest")]
        for color in sorted({o.color for o in env.objects.values()}):
            if sum(o.color == color for o in env.objects.values()) >= 2:
                choices.append(Selector("object", "nearest", color=color))
        selector = rng.choice(choices)
        near, far = resolve(env, selector), resolve(env, replace(selector, mode="farthest"))
        if near == far:
            raise TaskError("COUNTERFACTUAL_SAME_ANSWER")
        a, b = env.objects[near], env.objects[far]
        if kind == "language":
            other_selector = replace(selector, mode="farthest")
        else:
            if a.container_id or b.container_id:
                raise TaskError("COUNTERFACTUAL_REQUIRES_GROUND_OBJECTS")
            changes = [(a.id, "position", list(a.position), list(b.position)),
                       (b.id, "position", list(b.position), list(a.position))]
    elif kind == "color":
        choices = []
        for a in env.objects.values():
            for b in env.objects.values():
                if a.color != b.color:
                    selector = Selector("object", "color_shape", color=a.color, shape=a.shape) if a.shape == b.shape else Selector("object", "color", color=a.color)
                    if len(candidates(env, selector)) == 1:
                        choices.append((a, b, selector))
        if not choices:
            raise TaskError("NO_COLOR_INTERVENTION")
        a, b, selector = rng.choice(choices)
        changes = [(a.id, "color", a.color, b.color), (b.id, "color", b.color, a.color)]
    elif kind == "occupancy":
        destination = Selector("container", "nearest_empty")
        empty = env.containers[resolve(env, destination)]
        full = [c for c in env.containers.values() if len(c.object_ids) == 1]
        if not full:
            raise TaskError("NO_OCCUPIED_CONTAINER")
        source = rng.choice(full)
        distractor = env.objects[source.object_ids[0]]
        choices = [Selector("object", "color_shape", color=o.color, shape=o.shape)
                   for o in env.objects.values() if o.container_id is None]
        choices = [s for s in choices if len(candidates(env, s)) == 1]
        if not choices:
            raise TaskError("NO_DISTINCT_TRANSPORT_OBJECT")
        selector, operation = rng.choice(choices), "PICK_AND_PLACE"
        changes = [(distractor.id, "position", list(source.position), list(empty.position)),
                   (distractor.id, "container_id", source.id, empty.id),
                   (source.id, "object_ids", [distractor.id], []),
                   (empty.id, "object_ids", [], [distractor.id])]
    else:
        raise ValueError("Unknown counterfactual type")
    if operation == "PICK_AND_PLACE" and destination is None:
        destination, _ = disambiguate(env, Selector("container", "empty"), rng)
        if destination.position is not None:
            raise TaskError("COUNTERFACTUAL_COORDINATE_DESTINATION")
    task = Task((Subtask(operation, selector, destination),))
    changes = [dict(entity_id=e, field=f, before=a, after=b) for e, f, a, b in changes]
    try:
        other = apply_changes(observation(env), changes)
    except ValueError as error:
        raise TaskError("COUNTERFACTUAL_INVALID_SCENE") from error
    if kind == "occupancy":
        if resolve(other, selector) != resolve(env, selector) or resolve(other, destination) == resolve(env, destination):
            raise TaskError("COUNTERFACTUAL_UNCHANGED_DESTINATION")
    elif kind != "language" and resolve(other, selector) == resolve(env, selector):
        raise TaskError("COUNTERFACTUAL_UNCHANGED_TARGET")
    other_task = Task((Subtask(operation, other_selector, destination),)) if other_selector else task
    return [(env, task, []), (other, other_task, changes)]
