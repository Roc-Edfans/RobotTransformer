"""网格状态、实体占用与可交互位置。原子状态变更集中在 actions.py。"""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import yaml
from .entities import COLORS, SHAPES, Container, Object, Robot
from .astar import astar, neighbors


class GridEnvironment:
    """持有机器人、物体、容器、障碍、当前交互目标及执行轨迹。"""
    def __init__(self, width, height, robot, objects, containers, obstacles=()):
        self.width, self.height = width, height
        self.robot = robot
        objects, containers = list(objects), list(containers)
        ids = [e.id for e in objects + containers]
        if len(set(ids)) != len(ids):
            raise ValueError("Entity IDs must be globally unique")
        self.objects = {o.id: o for o in objects}
        self.containers = {c.id: c for c in containers}
        self.obstacles = set(obstacles)
        self.interaction_target = None
        self.terminated = False
        self.trajectory = [robot.position]
        self.current_action = "INITIAL"
        self.validate()

    @classmethod
    def from_config(cls, path=None, seed=None):
        path = Path(path) if path else Path(__file__).resolve().parents[1] / "configs/environment.yaml"
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if seed is not None:
            config["seed"] = seed
        return cls.random(**config)

    @classmethod
    def random(cls, width=10, height=10, object_count=(3, 6), container_count=(2, 4),
               obstacle_density=0.15, container_capacity=1, seed=42,
               max_generation_attempts=1000, initial_occupancy_prob=0.0, layout="uniform"):
        """按场景种子生成布置与占用，并筛选所有实体均可交互的初始地图。"""
        if not all(type(n) is int and n > 0 for n in
                   (width, height, container_capacity, max_generation_attempts)):
            raise ValueError("Dimensions, capacity and attempt limit must be positive integers")
        if not 0 <= obstacle_density < 1:
            raise ValueError("obstacle_density must be in [0, 1)")
        if not 0 <= initial_occupancy_prob <= 1 or layout not in {"uniform", "clustered", "separated"}:
            raise ValueError("Invalid initial occupancy probability or layout")
        rng = np.random.default_rng(seed)

        def count(spec):
            if type(spec) is int and spec >= 0:
                return spec
            if (isinstance(spec, (list, tuple)) and len(spec) == 2
                    and all(type(n) is int for n in spec) and 0 <= spec[0] <= spec[1]):
                return int(rng.integers(spec[0], spec[1] + 1))
            raise ValueError("Counts must be nonnegative integers or [min, max]")

        no, nc = count(object_count), count(container_count)
        nb = int(width * height * obstacle_density)
        if 1 + no + nc + nb > width * height:
            raise ValueError("Too many entities/obstacles for this map")
        for _ in range(max_generation_attempts):
            cells = [(int(i % width), int(i // width))
                     for i in rng.permutation(width * height)[:1 + no + nc + nb]]
            objects = [Object(f"object_{i}", str(rng.choice(COLORS)), str(rng.choice(SHAPES)), cells[1+i])
                       for i in range(no)]
            containers = [Container(f"container_{i}", str(rng.choice(COLORS)), cells[1+no+i], container_capacity)
                          for i in range(nc)]
            if layout != "uniform":
                # Weighted sampling without replacement keeps layouts random and collision-free.
                available = [(x, y) for x in range(width) for y in range(height) if (x, y) != cells[0]]
                corner = (int(rng.integers(2)), int(rng.integers(2)))
                for entity in objects + containers:
                    if layout == "clustered":
                        preferred = [int(x >= width/2) == corner[0] and int(y >= height/2) == corner[1] for x, y in available]
                    else:
                        side = corner[0] if isinstance(entity, Object) else 1-corner[0]
                        preferred = [int(x >= width/2) == side for x, y in available]
                    weights = np.array([8.0 if p else 1.0 for p in preferred])
                    entity.position = available.pop(int(rng.choice(len(available), p=weights/weights.sum())))
                indices = rng.choice(len(available), nb, replace=False)
                cells[1+no+nc:] = [available[int(i)] for i in indices]
            if initial_occupancy_prob:
                unplaced = list(objects)
                rng.shuffle(unplaced)
                for container in containers:
                    if unplaced and rng.random() < initial_occupancy_prob:
                        obj = unplaced.pop()
                        obj.container_id = container.id
                        obj.position = container.position
                        container.object_ids.append(obj.id)
            env = cls(width, height, Robot(cells[0], cells[0]), objects, containers, cells[1+no+nc:])
            if all(env.plan_to_entity(e) is not None for e in [*env.objects, *env.containers]):
                return env
        raise ValueError("Could not generate an interactable map within attempt limit")

    def entity(self, entity_id):
        return self.objects.get(entity_id) or self.containers.get(entity_id)

    def in_bounds(self, p):
        return (len(p) == 2 and all(type(v) is int for v in p)
                and 0 <= p[0] < self.width and 0 <= p[1] < self.height)

    def blocked_cells(self):
        return (self.obstacles | {c.position for c in self.containers.values()}
                | {o.position for o in self.objects.values() if not o.is_grasped})

    def interaction_positions(self, entity_id):
        entity = self.entity(entity_id)
        if entity is None or (isinstance(entity, Object) and entity.is_grasped):
            return []
        blocked = self.blocked_cells()
        return sorted(p for p in neighbors(entity.position) if self.in_bounds(p) and p not in blocked)

    def plan_to_entity(self, entity_id):
        """在目标实体的合法邻格中选择最短可达路径，路径平局时按终点排序。"""
        paths = [astar(self.robot.position, p, self.width, self.height, self.blocked_cells())
                 for p in self.interaction_positions(entity_id)]
        return min((p for p in paths if p is not None), key=lambda p: (len(p), p[-1]), default=None)

    def snapshot(self):
        """返回断开可变引用的完整诊断快照，可用于回放及画图。"""
        return {"width": self.width, "height": self.height, "robot": asdict(self.robot),
                "objects": [asdict(o) for o in self.objects.values()],
                "containers": [asdict(c) for c in self.containers.values()],
                "obstacles": sorted(self.obstacles), "terminated": self.terminated,
                "interaction_target": self.interaction_target,
                "trajectory": list(self.trajectory), "current_action": self.current_action}

    def validate(self):
        """检查坐标、占用、持物和容器成员的相互一致性。"""
        def require(condition, message):
            if not condition:
                raise ValueError(message)
        require(type(self.width) is int and type(self.height) is int
                and self.width > 0 and self.height > 0, "Invalid dimensions")
        entities = [*self.objects.values(), *self.containers.values()]
        require(all(self.in_bounds(p) for p in [self.robot.position, self.robot.initial_position,
                *self.obstacles, *(e.position for e in entities)]), "Invalid coordinates")
        require(all(e.color in COLORS for e in entities), "Invalid color")
        require(all(o.shape in SHAPES for o in self.objects.values()), "Invalid shape")
        occupied = set(self.obstacles)
        for c in self.containers.values():
            require(c.position not in occupied, "Container overlaps another entity")
            occupied.add(c.position)
            require(type(c.capacity) is int and c.capacity > 0 and len(c.object_ids) <= c.capacity,
                    "Invalid container capacity")
            require(len(set(c.object_ids)) == len(c.object_ids), "Duplicate container contents")
            for oid in c.object_ids:
                require(oid in self.objects and self.objects[oid].container_id == c.id,
                        "Inconsistent container contents")
        held = []
        for o in self.objects.values():
            if o.is_grasped:
                held.append(o.id)
                require(o.container_id is None and o.position == self.robot.position, "Invalid held object")
            elif o.container_id is not None:
                c = self.containers.get(o.container_id)
                require(c is not None and o.id in c.object_ids and o.position == c.position,
                        "Inconsistent placed object")
            else:
                require(o.position not in occupied, "Object overlaps another entity")
                occupied.add(o.position)
        require(held == ([] if self.robot.holding is None else [self.robot.holding]), "Invalid robot holding state")
        require(self.robot.position not in occupied, "Robot overlaps blocked cell")
        require(self.robot.initial_position not in occupied, "Initial robot cell is blocked")
