"""Coordinates are (x, y), with origin at the lower-left corner."""
from dataclasses import dataclass, field

Position = tuple[int, int]
COLORS = ("red", "blue", "green", "yellow", "purple")
SHAPES = ("cube", "sphere", "cylinder")


@dataclass
class Object:
    id: str
    color: str
    shape: str
    position: Position
    is_grasped: bool = False
    container_id: str | None = None


@dataclass
class Container:
    id: str
    color: str
    position: Position
    capacity: int = 1
    object_ids: list[str] = field(default_factory=list)

    @property
    def occupied(self) -> bool:
        return bool(self.object_ids)

    @property
    def full(self) -> bool:
        return len(self.object_ids) >= self.capacity


@dataclass
class Robot:
    position: Position
    initial_position: Position
    holding: str | None = None
