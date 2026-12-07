"""独立任务评价器。回放预测序列并判断子任务事件、顺序、EOS 和最终状态。"""
from dataclasses import dataclass, field
from environment import Action, execute
from .state_codec import restore_state
from .referent_resolver import resolve_subtask
from .task import TaskError


@dataclass
class Evaluation:
    success: bool
    reason: str
    completed_subtasks: int = 0
    boundaries: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    final_state: dict | None = None


def satisfied(env, subtask, resolved):
    target, destination = resolved["target"], resolved["destination"]
    if subtask.operation == "MOVE":
        return env.robot.position in env.interaction_positions(target)
    if subtask.operation == "GRASP":
        return env.robot.holding == target and env.objects[target].is_grasped
    if subtask.operation == "RETURN":
        return env.robot.position == env.robot.initial_position
    obj, container = env.objects[target], env.containers[destination]
    return (obj.container_id == destination and target in container.object_ids
            and obj.position == container.position and not obj.is_grasped)


def evaluate(initial_state, task, actions, keep_trace=False):
    """根据初始状态、结构化 Task 和预测动作判断成败。每个子任务开始时解析并冻结目标。"""
    env = restore_state(initial_state)
    completed, boundaries, trace = 0, [], []
    obligations = {}  # Latest explicitly requested state for each manipulated object.
    resolved, start = None, 0

    def outcome(ok, reason):
        return Evaluation(ok, reason, completed, boundaries, trace, env.snapshot())

    for index, raw in enumerate(actions):
        if env.terminated:
            return outcome(False, "ACTION_AFTER_EOS")
        if completed < len(task.subtasks) and resolved is None:
            try:
                resolved = resolve_subtask(env, task.subtasks[completed])
            except TaskError as error:
                return outcome(False, error.reason)
            start = index
        try:
            action = raw if isinstance(raw, Action) else Action(**raw)
        except (TypeError, ValueError):
            return outcome(False, "MALFORMED_ACTION")
        current = task.subtasks[completed] if completed < len(task.subtasks) else None
        held_before, container_before = env.robot.holding, env.interaction_target
        result = execute(env, action)
        if keep_trace:
            trace.append({"action_index": index, "action": {"name": action.name, "entity_id": action.entity_id},
                          "success": result.success, "reason": result.reason, "path": result.path,
                          "state": env.snapshot()})
        if not result.success:
            return outcome(False, "ILLEGAL_" + result.reason)
        if action.name == "EOS":
            if completed != len(task.subtasks):
                return outcome(False, "PREMATURE_EOS")
            continue
        if action.name == "GRASP":
            if current is None or current.operation not in {"GRASP", "PICK_AND_PLACE"} or action.entity_id != resolved["target"]:
                return outcome(False, "UNEXPECTED_GRASP")
        if action.name == "RELEASE":
            if (current is None or current.operation != "PICK_AND_PLACE"
                    or held_before != resolved["target"] or container_before != resolved["destination"]):
                return outcome(False, "UNEXPECTED_RELEASE")
        if current is not None:
            # Require an actual grasp/release event; an incidental movement cannot
            # discharge a manipulation request that was already true initially.
            event_matches = {"MOVE": action.name in {"MOVE", "RETURN"},
                             "RETURN": action.name in {"MOVE", "RETURN"},
                             "GRASP": action.name == "GRASP",
                             "PICK_AND_PLACE": action.name == "RELEASE"}[current.operation]
            if event_matches and satisfied(env, current, resolved):
                if current.operation in {"GRASP", "PICK_AND_PLACE"}:
                    obligations[resolved["target"]] = resolved["destination"] if current.operation == "PICK_AND_PLACE" else "held"
                boundaries.append({"subtask_index": completed, "resolved": resolved,
                                   "action_start": start, "action_end": index+1})
                completed += 1
                resolved = None
    if not env.terminated:
        return outcome(False, "MISSING_EOS")
    if completed != len(task.subtasks):
        return outcome(False, "INCOMPLETE_TASK")
    for oid, desired in obligations.items():
        if desired == "held":
            if env.robot.holding != oid or not env.objects[oid].is_grasped:
                return outcome(False, "FINAL_HOLDING_MISMATCH")
        elif env.objects[oid].container_id != desired or oid not in env.containers[desired].object_ids:
            return outcome(False, "FINAL_PLACEMENT_MISMATCH")
    if not satisfied(env, task.subtasks[-1], boundaries[-1]["resolved"]):
        return outcome(False, "FINAL_GOAL_MISMATCH")
    return outcome(True, "OK")
