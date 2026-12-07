"""在仿真对象、冻结初态、动作前动态状态和模型输入白名单之间转换。"""
from copy import deepcopy
import hashlib
import json
from environment import GridEnvironment
from environment.entities import Object, Container, Robot

OBSERVATION_KEYS = ("width", "height", "robot", "objects", "containers", "obstacles", "interaction_target")


def restore_state(state):
    state = deepcopy(state)
    robot = state["robot"]
    robot["position"] = tuple(robot["position"])
    robot["initial_position"] = tuple(robot["initial_position"])
    objects, containers = [], []
    for data in state["objects"]:
        data["position"] = tuple(data["position"])
        objects.append(Object(**data))
    for data in state["containers"]:
        if "occupied" in data and data.pop("occupied") != bool(data["object_ids"]):
            raise ValueError("Inconsistent observed container occupancy")
        data["position"] = tuple(data["position"])
        containers.append(Container(**data))
    env = GridEnvironment(state["width"], state["height"], Robot(**robot), objects, containers,
                          [tuple(p) for p in state["obstacles"]])
    env.interaction_target = state.get("interaction_target")
    env.terminated = state.get("terminated", False)
    env.current_action = state.get("current_action", "INITIAL")
    env.trajectory = [tuple(p) for p in state.get("trajectory", [env.robot.position])]
    if env.interaction_target is not None and env.entity(env.interaction_target) is None:
        raise ValueError("Invalid saved interaction target")
    if not env.trajectory or env.trajectory[-1] != env.robot.position or any(not env.in_bounds(p) for p in env.trajectory):
        raise ValueError("Invalid saved trajectory")
    env.validate()
    return env


def observation(env):
    """Same physical schema for initial and pre-action states, without any history."""
    snapshot = env.snapshot()
    for c in snapshot["containers"]:
        c["occupied"] = bool(c["object_ids"])
    return json.loads(json.dumps({k: snapshot[k] for k in OBSERVATION_KEYS}))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def state_hash(state):
    data = observation(restore_state(state))
    data["objects"].sort(key=lambda x: x["id"])
    data["containers"].sort(key=lambda x: x["id"])
    data["obstacles"] = sorted(data["obstacles"])
    return digest(data)


def model_input(sample):
    """仅保留英文指令与初始物理观测用于模型输入。"""
    return {"instruction": sample["instruction"], "initial_state": observation(restore_state(sample["initial_state"]))}


def feedback_input(instruction, live_env):
    """At inference, pass the environment produced by the model's OWN actions."""
    return {"instruction": instruction, "state": observation(live_env)}


def dynamic_state(state):
    return {"robot": {k: state["robot"][k] for k in ("position", "holding")},
            "interaction_target": state["interaction_target"],
            "objects": [{k: o[k] for k in ("id", "position", "is_grasped", "container_id")} for o in state["objects"]],
            "containers": [{"id": c["id"], "object_ids": list(c["object_ids"])} for c in state["containers"]]}


def state_before_action(sample, index):
    """将第 t 个动作的动态字段合并到初始静态字段，返回执行该动作前的观测。"""
    state = deepcopy(sample["initial_state"])
    dynamic = sample["action_states"][index]
    if set(dynamic) != {"robot", "interaction_target", "objects", "containers"}:
        raise ValueError("Unexpected dynamic state fields")
    if set(dynamic["robot"]) != {"position", "holding"}:
        raise ValueError("Unexpected dynamic robot fields")
    state["robot"].update(dynamic["robot"])
    state["interaction_target"] = dynamic["interaction_target"]
    for collection in ("objects", "containers"):
        by_id = {e["id"]: e for e in dynamic[collection]}
        fields = {"id", "position", "is_grasped", "container_id"} if collection == "objects" else {"id", "object_ids"}
        if any(set(e) != fields for e in dynamic[collection]):
            raise ValueError("Unexpected dynamic entity fields")
        if len(by_id) != len(dynamic[collection]) or set(by_id) != {e["id"] for e in state[collection]}:
            raise ValueError("Dynamic entity set mismatch")
        for entity in state[collection]:
            entity.update(by_id[entity["id"]])
            if collection == "containers":
                entity["occupied"] = bool(entity["object_ids"])
    return observation(restore_state(state))
