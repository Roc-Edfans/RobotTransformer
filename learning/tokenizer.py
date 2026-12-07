"""英文词、状态序列与动作的确定性编号。所有阶段共用 21 项动作词表。"""
import re
from collections import Counter
from dataset.state_codec import model_input
from environment.entities import COLORS, SHAPES

SPECIAL = ["PAD", "UNK", "SRC_BOS", "SRC_EOS", "SEP"]
ACTION_TOKENS = (["PAD", "BOS"] + [f"MOVE_object_{i}" for i in range(6)]
                 + [f"MOVE_container_{i}" for i in range(4)]
                 + [f"GRASP_object_{i}" for i in range(6)] + ["RELEASE", "RETURN", "EOS"])
ACTION_TO_ID = {t: i for i, t in enumerate(ACTION_TOKENS)}


def words(instruction):
    """按小写字词、数字和标点切分英文指令。"""
    return re.findall(r"[a-z]+|\d+|[^\w\s]", instruction.lower())


def state_tokens(state, return_positions=False):
    """将物理状态展成 M2 的词序列，必要时返回实体 ID 的定义位置。"""
    def position(p):
        return [f"x_{p[0]}", f"y_{p[1]}"]
    r = state["robot"]
    tokens = ["width", str(state["width"]), "height", str(state["height"]),
              "robot", *position(r["position"]), "home", *position(r["initial_position"]),
              "holding", r["holding"] or "none"]
    positions = {}  # Only definition IDs, never references in relation fields.
    for o in sorted(state["objects"], key=lambda x: x["id"]):
        positions[o['id']] = len(tokens) + 1
        tokens += ["object", o["id"], o["color"], o["shape"], *position(o["position"]),
                   "grasped", str(o["is_grasped"]).lower(), "in", o["container_id"] or "none"]
    for c in sorted(state["containers"], key=lambda x: x["id"]):
        positions[c['id']] = len(tokens) + 1
        tokens += ["container", c["id"], c["color"], *position(c["position"]),
                   "capacity", str(c["capacity"]), "occupied", str(bool(c["object_ids"])).lower(),
                   "members", *sorted(c["object_ids"]), "end"]
    tokens += ["obstacles"]
    for p in sorted(state["obstacles"]):
        tokens += position(p)
    tokens += ["interaction", state["interaction_target"] or "none"]
    return (tokens, positions) if return_positions else tokens


def action_ids(actions):
    """将动作名称与可选实体 ID 合并成原子动作编号。"""
    return [ACTION_TO_ID[a["name"] + ("_" + a["entity_id"] if a.get("entity_id") else "")]
            for a in actions]


def ids_to_actions(ids):
    """还原动作字典并在 EOS 截断，PAD 和 BOS 为保留项。"""
    actions = []
    for idx in ids:
        token = ACTION_TOKENS[int(idx)]
        if token in {"PAD", "BOS"}:
            raise ValueError("PAD/BOS are not executable actions")
        parts = token.split("_", 1)
        actions.append({"name": parts[0], "entity_id": parts[1] if len(parts) == 2 else None})
        if token == "EOS":
            break
    return actions


class Tokenizer:
    """维护训练词表。M2 使用状态词序列，M3 起的实体模型共享语言词和实体行。"""
    def __init__(self, tokens, architecture='m2'):
        if tokens[:5] != SPECIAL or len(set(tokens)) != len(tokens):
            raise ValueError("Invalid vocabulary")
        self.tokens = list(tokens)
        self.token_to_id = {t: i for i, t in enumerate(tokens)}
        self.architecture = architecture

    @property
    def uses_entity_rows(self):
        return self.architecture in {'m3', 'm4', 'm5', 'm6'}

    @classmethod
    def build(cls, training_samples):
        language = {t for s in training_samples for t in words(s["instruction"])}
        # Known V3 environment space, never inferred from held-out samples.
        state = set(COLORS + SHAPES) | set("width height robot home holding none object grasped true false in container capacity occupied members end obstacles interaction".split())
        state |= {str(i) for i in range(11)}
        state |= {f"{axis}_{i}" for axis in ("x", "y") for i in range(10)}
        state |= {f"object_{i}" for i in range(6)} | {f"container_{i}" for i in range(4)}
        return cls(SPECIAL + sorted(language | state))

    def encode(self, sample):
        """先走观测白名单，再按架构输出一维 token 流或由 23 列行组成的序列。"""
        safe = model_input(sample)
        if self.uses_entity_rows:
            from models.entity_encoder import encode_entities
            language = ['SRC_BOS', *words(safe['instruction']), 'SEP']
            rows = [[self.token_to_id.get(t, 1)] + [0.]*22 for t in language]
            return rows + encode_entities(safe['initial_state'], self.token_to_id) + [[3.] + [0.]*22]
        prefix = ["SRC_BOS", *words(safe["instruction"]), "SEP"]
        state, positions = state_tokens(safe['initial_state'], return_positions=True)
        ids = [self.token_to_id.get(t, 1) for t in prefix + state + ['SRC_EOS']]
        if self.architecture == 'm4a':
            from models.entity_encoder import entity_index
            rows = [[i, 0] for i in ids]
            for entity, position in positions.items():
                rows[len(prefix) + position][1] = entity_index(entity)
            return rows  # [word ID, definition entity index]; second column is metadata.
        return ids

    def decode(self, ids):
        return [self.tokens[int(i)] for i in ids]

    def statistics(self, samples):
        lengths = {k: [] for k in ("instruction", "state", "input", "actions")}
        unknown, total = Counter(), 0
        for sample in samples:
            safe = model_input(sample)
            language, state = words(safe["instruction"]), state_tokens(safe["initial_state"])
            if self.uses_entity_rows:
                from models.entity_encoder import encode_entities
                state = encode_entities(safe['initial_state'], self.token_to_id)
            for k, n in zip(lengths, (len(language), len(state), len(language)+len(state)+3,
                                      len(sample["actions"]))):
                lengths[k].append(n)
            unknown.update(t for t in (language if self.uses_entity_rows else language + state) if t not in self.token_to_id)
            total += len(language) + len(state)
        return {"lengths": {k: {"min": min(v), "max": max(v), "mean": sum(v)/len(v)}
                            for k, v in lengths.items()}, "unknown_counts": dict(unknown),
                "unknown_count": sum(unknown.values()), "token_count": total,
                "unknown_ratio": sum(unknown.values()) / total}
