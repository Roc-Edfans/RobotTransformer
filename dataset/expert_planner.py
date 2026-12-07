"""数据生成使用的专家规划器，经解析后展开结构化子任务，再复用物理执行器。"""
from copy import deepcopy
from dataclasses import asdict
from environment import Action, execute
from .referent_resolver import resolve_subtask
from .task import TaskError
from .state_codec import observation


def expand(subtask, resolved):
    """按子任务操作及已解析的实体生成原子动作。"""
    oid, cid = resolved["target"], resolved["destination"]
    return {"MOVE": [Action("MOVE", oid)],
            "GRASP": [Action("MOVE", oid), Action("GRASP", oid)],
            "PICK_AND_PLACE": [Action("MOVE", oid), Action("GRASP", oid), Action("MOVE", cid), Action("RELEASE")],
            "RETURN": [Action("RETURN")]}[subtask.operation]


def execute_subtask(env, subtask, pre_states=None):
    """在环境中解析一个子任务、执行其动作并记录执行边界。"""
    resolved = resolve_subtask(env, subtask)
    actions = expand(subtask, resolved)
    for action in actions:
        if pre_states is not None:
            pre_states.append(observation(env))
        result = execute(env, action)
        if not result.success:
            raise TaskError("ACTION_" + result.reason)
    return actions, resolved


def plan(initial_env, task, pre_states=None):
    """在初态副本中规划全部子任务，返回动作序列与执行元数据。"""
    env = deepcopy(initial_env)
    actions, metadata = [], []
    for index, subtask in enumerate(task.subtasks):
        start = len(actions)
        step_actions, resolved = execute_subtask(env, subtask, pre_states)
        actions.extend(step_actions)
        metadata.append({"subtask_index": index, "resolved": resolved,
                         "action_start": start, "action_end": len(actions)})
    if pre_states is not None:
        pre_states.append(observation(env))
    result = execute(env, Action("EOS"))
    if not result.success:
        raise TaskError("ACTION_" + result.reason)
    actions.append(Action("EOS"))
    return [asdict(a) for a in actions], {"subtasks": metadata, "interval_convention": "zero_based_half_open"}
