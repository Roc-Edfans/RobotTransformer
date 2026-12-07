"""Typed, ID-free task semantics; selectors survive serialization unchanged."""
from dataclasses import asdict, dataclass

OBJECT_MODES = ("attribute", "color", "shape", "color_shape", "coordinate", "leftmost", "rightmost",
                "topmost", "bottommost", "nearest", "farthest", "relative_left",
                "relative_right", "relative_up", "relative_down")
CONTAINER_MODES = ("attribute", "color", "coordinate", "empty", "color_empty", "nearest_empty",
                   "nearest", "farthest", "leftmost", "rightmost", "topmost", "bottommost")


class TaskError(ValueError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class Selector:
    kind: str
    mode: str
    color: str | None = None
    shape: str | None = None
    position: tuple[int, int] | None = None
    reference: "Selector | None" = None
    occupied: bool | None = None

    def __post_init__(self):
        from environment.entities import COLORS, SHAPES
        modes = OBJECT_MODES if self.kind == "object" else CONTAINER_MODES if self.kind == "container" else ()
        if self.mode not in modes:
            raise TaskError("INVALID_SELECTOR_MODE")
        if self.mode in {"color", "color_shape", "color_empty"} and self.color is None:
            raise TaskError("INVALID_COLOR_FIELD")
        if self.color is not None and self.color not in COLORS:
            raise TaskError("INVALID_COLOR")
        if self.mode in {"shape", "color_shape"} and self.shape is None:
            raise TaskError("INVALID_SHAPE_FIELD")
        if self.shape is not None and self.shape not in SHAPES:
            raise TaskError("INVALID_SHAPE")
        if self.shape is not None and self.kind != "object":
            raise TaskError("CONTAINERS_HAVE_NO_SHAPE")
        if self.occupied is not None and (self.kind != "container" or type(self.occupied) is not bool):
            raise TaskError("INVALID_OCCUPANCY_FILTER")
        if self.mode in {"empty", "color_empty", "nearest_empty"}:
            if self.occupied is True:
                raise TaskError("CONFLICTING_OCCUPANCY")
            object.__setattr__(self, "occupied", False)
        if self.mode == "coordinate" and self.position is None:
            raise TaskError("MISSING_COORDINATE")
        if self.position is not None and (len(self.position) != 2 or any(type(x) is not int for x in self.position)):
            raise TaskError("INVALID_COORDINATE")
        if self.mode.startswith("relative_") != (self.reference is not None):
            raise TaskError("INVALID_REFERENCE")
        if self.reference is not None and self.reference.kind != "object":
            raise TaskError("REFERENCE_MUST_BE_OBJECT")
        if self.reference is not None and self.reference.reference is not None:
            raise TaskError("REFERENCE_DEPTH_EXCEEDED")
        # Canonical aliases make surface-language round trips unambiguous.
        if self.mode in {"attribute", "color", "shape", "color_shape", "empty", "color_empty", "coordinate"}:
            mode = "attribute"
            if self.color:
                mode = "color"
            if self.shape:
                mode = "color_shape" if self.color else "shape"
            if self.occupied is False:
                mode = "color_empty" if self.color else "empty"
            if self.position is not None:
                mode = "coordinate"
            object.__setattr__(self, "mode", mode)
        if self.kind == "container" and self.mode == "nearest" and self.occupied is False:
            object.__setattr__(self, "mode", "nearest_empty")

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if data.get("position") is not None:
            data["position"] = tuple(data["position"])
        if data.get("reference") is not None:
            data["reference"] = cls.from_dict(data["reference"])
        return cls(**data)


@dataclass(frozen=True)
class Subtask:
    operation: str
    target: Selector | None = None
    destination: Selector | None = None

    def __post_init__(self):
        if self.operation not in {"MOVE", "GRASP", "PICK_AND_PLACE", "RETURN"}:
            raise TaskError("INVALID_OPERATION")
        if (self.operation != "RETURN") != (self.target is not None):
            raise TaskError("INVALID_TASK_TARGET")
        if (self.operation == "PICK_AND_PLACE") != (self.destination is not None):
            raise TaskError("INVALID_DESTINATION")
        if self.operation in {"GRASP", "PICK_AND_PLACE"} and self.target.kind != "object":
            raise TaskError("OBJECT_REQUIRED")
        if self.destination is not None and self.destination.kind != "container":
            raise TaskError("CONTAINER_REQUIRED")


@dataclass(frozen=True)
class Task:
    subtasks: tuple[Subtask, ...]
    reference_time: str = "subtask_start"
    distance_metric: str = "euclidean"

    def __post_init__(self):
        if not self.subtasks or self.reference_time != "subtask_start" or self.distance_metric != "euclidean":
            raise TaskError("INVALID_TASK_SEMANTICS")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        tasks = []
        for s in data["subtasks"]:
            tasks.append(Subtask(s["operation"],
                         Selector.from_dict(s["target"]) if s.get("target") else None,
                         Selector.from_dict(s["destination"]) if s.get("destination") else None))
        return cls(tuple(tasks), data.get("reference_time", "subtask_start"), data.get("distance_metric", "euclidean"))
