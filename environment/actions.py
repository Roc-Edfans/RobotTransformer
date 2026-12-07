"""定义原子动作及物理执行规则。非法动作保持环境原状态。"""
from dataclasses import dataclass, field
from .astar import astar, manhattan


@dataclass(frozen=True)
class Action:
    """动作名称与可选目标实体，可从模型的动作词表解码。"""
    name: str
    entity_id: str | None = None

    def __str__(self):
        return f"{self.name}({self.entity_id})" if self.entity_id is not None else self.name


@dataclass
class ActionResult:
    """一次物理执行的成败、原因和移动路径。"""
    success: bool
    reason: str
    path: list[tuple[int, int]] = field(default_factory=list)


def execute(env, action: Action) -> ActionResult:
    """更新机器人与物体、容器的物理状态。任务是否完成由独立评价器判定。"""
    def fail(reason):
        return ActionResult(False, reason)

    if env.terminated:
        return fail("SEQUENCE_TERMINATED")
    name, target = action.name, action.entity_id
    if name not in {"MOVE", "GRASP", "RELEASE", "RETURN", "EOS"}:
        return fail("UNKNOWN_ACTION")
    if (name in {"MOVE", "GRASP"}) != (target is not None):
        return fail("INVALID_ARGUMENTS")
    path = []
    if name in {"MOVE", "RETURN"}:
        if name == "MOVE":
            entity = env.entity(target)
            if entity is None:
                return fail("UNKNOWN_ENTITY")
            if target == env.robot.holding:
                return fail("TARGET_IS_HELD")
            path = env.plan_to_entity(target)
        else:
            path = astar(env.robot.position, env.robot.initial_position,
                         env.width, env.height, env.blocked_cells())
        if path is None:
            return fail("UNREACHABLE_TARGET")
        for position in path[1:]:
            env.robot.position = position
            if env.robot.holding is not None:
                env.objects[env.robot.holding].position = position
            env.trajectory.append(position)
        env.interaction_target = target if name == "MOVE" else None
    elif name == "GRASP":
        obj = env.objects.get(target)
        if obj is None:
            return fail("UNKNOWN_OBJECT")
        if env.robot.holding is not None:
            return fail("ALREADY_HOLDING")
        if env.robot.position not in env.interaction_positions(target):
            return fail("NOT_AT_OBJECT")
        if obj.container_id is not None:
            env.containers[obj.container_id].object_ids.remove(obj.id)
        obj.container_id = None
        obj.is_grasped = True
        obj.position = env.robot.position
        env.robot.holding = obj.id
    elif name == "RELEASE":
        if env.robot.holding is None:
            return fail("NOT_HOLDING")
        container = env.containers.get(env.interaction_target)
        if container is None:
            return fail("NO_CONTAINER_TARGET")
        if manhattan(env.robot.position, container.position) != 1:
            return fail("NOT_AT_CONTAINER")
        if container.full:
            return fail("CONTAINER_FULL")
        obj = env.objects[env.robot.holding]
        obj.is_grasped = False
        obj.container_id = container.id
        obj.position = container.position
        container.object_ids.append(obj.id)
        env.robot.holding = None
    else:
        env.terminated = True
    env.current_action = str(action)
    env.validate()
    return ActionResult(True, "OK", path)


def execute_sequence(env, actions):
    """按顺序在同一环境执行，首个失败或 EOS 终止。"""
    results = []
    for action in actions:
        result = execute(env, action)
        results.append(result)
        if not result.success or env.terminated:
            break
    return results
