"""四邻接等步长的 A* 路径规划。动作执行器据此选择可到达的交互格。"""
import heapq
from .entities import Position


def neighbors(position: Position):
    """枚举当前坐标的上下左右四个邻居。"""
    x, y = position
    return ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1))


def manhattan(a: Position, b: Position) -> int:
    """计算网格两点的曼哈顿距离，用作 A* 的启发式。"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(start: Position, goal: Position, width: int, height: int,
          blocked: set[Position]) -> list[Position] | None:
    """输入起点、终点、边界和阻塞格。返回包含起止点的路径，不可达时返回 None。"""
    def legal(p):
        return 0 <= p[0] < width and 0 <= p[1] < height and p not in blocked

    if not legal(start) or not legal(goal):
        return None
    queue = [(manhattan(start, goal), 0, start)]
    costs = {start: 0}
    parent = {}
    while queue:
        _, distance, current = heapq.heappop(queue)
        if distance != costs[current]:
            continue
        if current == goal:
            path = [current]
            while current in parent:
                current = parent[current]
                path.append(current)
            return path[::-1]
        for nxt in neighbors(current):
            candidate = distance + 1
            if legal(nxt) and candidate < costs.get(nxt, float("inf")):
                costs[nxt] = candidate
                parent[nxt] = current
                heapq.heappush(queue, (candidate + manhattan(nxt, goal), candidate, nxt))
    return None
