"""Resolve predicates at the supplied state. Distance ties are never ID-broken."""
from .task import Selector, Subtask, TaskError


def squared_distance(a, b):
    return (a[0]-b[0])**2 + (a[1]-b[1])**2


def candidates(env, selector: Selector):
    pool = list((env.objects if selector.kind == "object" else env.containers).values())
    mode = selector.mode
    if selector.color is not None:
        pool = [e for e in pool if e.color == selector.color]
    if selector.shape is not None:
        pool = [e for e in pool if e.shape == selector.shape]
    if selector.occupied is not None:
        pool = [e for e in pool if e.occupied == selector.occupied]
    origin = env.robot.position
    if mode.startswith("relative_"):
        reference = env.entity(resolve(env, selector.reference))
        origin = reference.position
        axis, sign = {"relative_left": (0, -1), "relative_right": (0, 1),
                      "relative_up": (1, 1), "relative_down": (1, -1)}[mode]
        pool = [e for e in pool if e.id != reference.id and sign*(e.position[axis]-origin[axis]) > 0]
    if pool and mode in {"leftmost", "rightmost", "topmost", "bottommost"}:
        axis = 0 if mode in {"leftmost", "rightmost"} else 1
        extreme = (min if mode in {"leftmost", "bottommost"} else max)(e.position[axis] for e in pool)
        pool = [e for e in pool if e.position[axis] == extreme]
    if pool and (mode in {"nearest", "farthest", "nearest_empty"} or mode.startswith("relative_")):
        distance = (max if mode == "farthest" else min)(squared_distance(e.position, origin) for e in pool)
        pool = [e for e in pool if squared_distance(e.position, origin) == distance]
    # Additional coordinate is a conjunction AFTER the original ranking. It never changes its scope.
    if selector.position is not None:
        pool = [e for e in pool if e.position == selector.position]
    return pool


def resolve(env, selector):
    matches = candidates(env, selector)
    if not matches:
        raise TaskError("NO_REFERENT")
    if len(matches) != 1:
        raise TaskError("AMBIGUOUS_REFERENT")
    return matches[0].id


def resolve_subtask(env, subtask: Subtask):
    """Resolve BOTH transport roles before any action executes."""
    return {"target": resolve(env, subtask.target) if subtask.target else None,
            "destination": resolve(env, subtask.destination) if subtask.destination else None}
