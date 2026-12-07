"""在冻结模板族中生成英文任务指令，并为数据审计提供反向解析。"""
from dataclasses import dataclass
import re
from .task import Selector, Subtask, Task, TaskError

PATTERNS = {
    "direct": {
        "MOVE": ("move to {target}", "go to {target}"),
        "GRASP": ("pick up {target}", "grab {target}"),
        "PICK_AND_PLACE": ("put {target} into {destination}", "place {target} into {destination}"),
        "RETURN": ("return home", "go back to the starting position")},
    "polite": {
        "MOVE": ("please move to {target}", "please go to {target}"),
        "GRASP": ("please grab {target}", "please pick up {target}"),
        "PICK_AND_PLACE": ("please place {target} into {destination}", "please put {target} into {destination}"),
        "RETURN": ("please return home", "please go back to the starting position")},
    "postposed": {
        "MOVE": ("move to {target}, please", "go to {target}, please"),
        "GRASP": ("pick up {target}, please", "grab {target}, please"),
        "PICK_AND_PLACE": ("put {target} into {destination}, please", "place {target} into {destination}, please"),
        "RETURN": ("return home, please", "go back to the starting position, please")}}

DIRECTIONS = {"relative_left": "to the left of", "relative_right": "to the right of",
              "relative_up": "above", "relative_down": "below"}
GEOMETRY = {"nearest": "nearest", "nearest_empty": "nearest", "farthest": "farthest",
            "leftmost": "leftmost", "rightmost": "rightmost", "topmost": "topmost", "bottommost": "bottommost"}
CONNECTORS = ("then", "next", "after that", "finally")


def describe(selector, variant=0):
    words = ["the"]
    geometry = "nearest" if selector.reference else GEOMETRY.get(selector.mode)
    if geometry:
        words.append("closest" if geometry == "nearest" and variant else geometry)
    if selector.occupied is not None:
        words.append("occupied" if selector.occupied else "empty")
    if selector.color:
        words.append(selector.color)
    words.append("box" if selector.kind == "container" else selector.shape or "object")
    text = " ".join(words)
    if selector.position is not None:
        text += f" at ({selector.position[0]}, {selector.position[1]})"
    if selector.reference:
        text += " " + DIRECTIONS[selector.mode] + " " + describe(selector.reference, variant)
    return text


def parse_description(text):
    reference, mode = None, "attribute"
    for candidate, phrase in DIRECTIONS.items():
        marker = " " + phrase + " "
        if marker in text:
            text, ref = text.split(marker, 1)
            reference, mode = parse_description(ref), candidate
            break
    position = None
    match = re.search(r" at \((-?\d+), (-?\d+)\)$", text)
    if match:
        position = (int(match[1]), int(match[2]))
        text = text[:match.start()]
    words = text.split()
    if not words or words.pop(0) != "the":
        raise TaskError("INVALID_ENGLISH_REFERENT")
    geometric_words = {"nearest", "closest", "farthest", "leftmost", "rightmost", "topmost", "bottommost"}
    geometry = words.pop(0) if words and words[0] in geometric_words else None
    if reference and geometry not in {"nearest", "closest"}:
        raise TaskError("RELATIVE_NEAREST_REQUIRED")
    if not reference and geometry:
        mode = "nearest" if geometry == "closest" else geometry
    occupied = None
    if words and words[0] in {"empty", "occupied"}:
        occupied = words.pop(0) == "occupied"
    color = words.pop(0) if words and words[0] in {"red", "blue", "green", "yellow", "purple"} else None
    if len(words) != 1 or words[0] not in {"object", "cube", "sphere", "cylinder", "box"}:
        raise TaskError("INVALID_ENGLISH_NOUN")
    noun = words[0]
    return Selector("container" if noun == "box" else "object", mode, color,
                    noun if noun in {"cube", "sphere", "cylinder"} else None, position, reference, occupied)


def parse_instruction(instruction):
    """把本工程模板生成的文本还原为 Task，用于生成后核验。"""
    if not instruction.endswith("."):
        raise TaskError("INVALID_SENTENCE")
    clauses = re.split(r", (?:then|next|after that|finally) ", instruction[:-1].lower())
    subtasks = []
    for clause in clauses:
        matches = []
        for family in PATTERNS.values():
            for operation, variants in family.items():
                for template in variants:
                    pattern = re.escape(template).replace(re.escape("{target}"), r"(?P<target>.+?)").replace(re.escape("{destination}"), r"(?P<destination>.+?)")
                    match = re.fullmatch(pattern, clause)
                    if match:
                        try:
                            groups = match.groupdict()
                            matches.append(Subtask(operation,
                                parse_description(groups["target"]) if "target" in groups else None,
                                parse_description(groups["destination"]) if "destination" in groups else None))
                        except TaskError:
                            pass
        if len(matches) != 1:
            raise TaskError("AMBIGUOUS_LANGUAGE_PARSE")
        subtasks.append(matches[0])
    return Task(tuple(subtasks))


@dataclass
class Language:
    instruction: str
    template_ids: list[str]
    template_family_ids: list[str]


def render_recorded_templates(task, template_ids, families):
    if len(template_ids) != len(task.subtasks) or len(families) != len(task.subtasks):
        raise TaskError("TEMPLATE_COUNT_MISMATCH")
    clauses, connectors = [], []
    for index, (subtask, tid, family) in enumerate(zip(task.subtasks, template_ids, families)):
        variant = int(tid.split(".")[2])
        if variant not in (0, 1) or tid != f"{family}.{subtask.operation}.{variant}":
            raise TaskError("INVALID_TEMPLATE_ID")
        clauses.append(PATTERNS[family][subtask.operation][variant].format(
            target=describe(subtask.target, variant) if subtask.target else "",
            destination=describe(subtask.destination, variant) if subtask.destination else ""))
        connectors.append(CONNECTORS[(index+2*variant) % len(CONNECTORS)])
    text = clauses[0]
    for index in range(1, len(clauses)):
        connector = connectors[index]
        if connector == "finally" and index != len(clauses)-1:
            connector = "then"
        text += f", {connector} {clauses[index]}"
    return text[0].upper() + text[1:] + "."


def generate_language(task, rng, families):
    """将结构化 Task 渲染为英文指令，并记录模板 ID 和模板族。"""
    family_ids = [rng.choice(families) for _ in task.subtasks]
    ids = [f"{family}.{subtask.operation}.{rng.randrange(2)}" for subtask, family in zip(task.subtasks, family_ids)]
    instruction = render_recorded_templates(task, ids, family_ids)
    if parse_instruction(instruction) != task:
        raise TaskError("LANGUAGE_SEMANTICS_MISMATCH")
    return Language(instruction, ids, family_ids)
