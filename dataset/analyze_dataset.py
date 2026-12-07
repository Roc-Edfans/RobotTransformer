"""Full replay and group/pair audits; concise statistics and comparison artifacts."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np
from environment import GridEnvironment, Action, execute
from .language_generator import parse_instruction, render_recorded_templates
from .split_manager import load_config, combinations, families_for, environment_parameters
from .state_codec import OBSERVATION_KEYS, observation, digest, state_hash, restore_state, dynamic_state, state_before_action
from .task import Task, Selector
from .task_evaluator import evaluate
from .task_generator import difficulty
from .referent_resolver import candidates, resolve
from .counterfactual import apply_changes


def read_samples(directory, config):
    for split in config["splits"]:
        with (Path(directory) / f"{split}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def words(text):
    return re.findall(r"[a-z]+|[0-9]+", text.lower())


def summary(values):
    return {"min": int(min(values)), "max": int(max(values)), "mean": float(np.mean(values)),
            "median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def all_selectors(task):
    for subtask in task.subtasks:
        for selector in (subtask.target, subtask.destination):
            if selector:
                yield selector
                if selector.reference:
                    yield selector.reference


def audit(samples, config, *, seed_ranges=None, pair_quotas=None):
    groups, seeds, states, inputs, ids, pairs = {}, {}, {}, set(), set(), defaultdict(list)
    base_cache, group_layouts, stats, actual_answers = {}, {}, {}, {}
    heldout = {tuple(p) for p in config["heldout_combinations"]}
    observed_pairs = defaultdict(set)
    pre_state_count = 0
    for row in samples:
        split, group = row["split"], row["scene_group_id"]
        if split not in config["splits"]:
            raise ValueError("Unknown split")
        if group in groups and groups[group] != split:
            raise ValueError("Scene group leakage")
        groups[group] = split
        seed = row["environment_seed"]
        if seed in seeds and seeds[seed] != group:
            raise ValueError("Base seed split/group leakage")
        seeds[seed] = group
        spec = config["splits"][split]
        original_range = (spec["seed_start"], spec["seed_start"] + spec["count"]*config["max_attempts_per_sample"])
        ranges = (seed_ranges or {}).get(split, [original_range])
        if not any(start <= seed < end for start, end in ranges):
            raise ValueError("Seed outside split range")
        initial = row["initial_state"]
        if set(initial) != set(OBSERVATION_KEYS):
            raise ValueError("Initial state schema leakage")
        before = digest(initial)
        env = restore_state(initial)
        if observation(env) != initial or env.robot.holding is not None or env.robot.position != env.robot.initial_position or env.interaction_target is not None:
            raise ValueError("Invalid initial observation")
        layout = row["environment_metadata"]["layout"]
        allowed = [config["heldout_layout"]] if split == "test_layout" else config["train_layouts"]
        if layout not in allowed:
            raise ValueError("Layout split leakage")
        if group in group_layouts and group_layouts[group] != layout:
            raise ValueError("Scene group layout mismatch")
        group_layouts[group] = layout
        parameters = environment_parameters(config, split)
        if group not in base_cache:
            base_cache[group] = observation(GridEnvironment.random(seed=seed, layout=layout, **parameters))
        expected = observation(apply_changes(base_cache[group], row["environment_metadata"]["changes"]))
        if expected != initial:
            raise ValueError("Seeded initial state/variant mismatch")
        h = state_hash(initial)
        if h in states and states[h] != (split, group):
            raise ValueError("Duplicate environment across scene groups")
        states[h] = (split, group)
        fingerprint = digest([initial, row["instruction"]])
        if fingerprint in inputs or row["sample_id"] in ids:
            raise ValueError("Duplicate environment+instruction sample")
        inputs.add(fingerprint); ids.add(row["sample_id"])
        task = Task.from_dict(row["task"])
        n = len(task.subtasks)
        if row["num_subtasks"] != n or n not in (config["length_test_lengths"] if split == "test_length" else config["subtask_lengths"]):
            raise ValueError("Length split violation")
        if not row["instruction"].isascii() or "object_" in row["instruction"] or "container_" in row["instruction"]:
            raise ValueError("English/internal ID violation")
        if parse_instruction(row["instruction"]) != task:
            raise ValueError("Language/task mismatch")
        if not set(row["template_family_ids"]) <= set(families_for(config, split)):
            raise ValueError("Language split leakage")
        if render_recorded_templates(task, row["template_ids"], row["template_family_ids"]) != row["instruction"]:
            raise ValueError("Template metadata mismatch")
        task_pairs = combinations(task)
        if bool(task_pairs & heldout) != (split == "test_composition"):
            raise ValueError("Composition split violation")
        observed_pairs[split].update(task_pairs)
        if row["task_type"] != (task.subtasks[0].operation if n == 1 else "COMPOSITE"):
            raise ValueError("Wrong task type")
        if row["action_states_format"] != "dynamic" or len(row["action_states"]) != len(row["actions"]):
            raise ValueError("Pre-action state count/format mismatch")
        pre_states = []
        for index, raw in enumerate(row["actions"]):
            if set(raw) != {"name", "entity_id"}:
                raise ValueError("Action format mismatch")
            state = observation(env)
            if row["action_states"][index] != dynamic_state(state) or state_before_action(row, index) != state:
                raise ValueError("Pre-action state timing or future-state leakage")
            pre_states.append(state)
            if not execute(env, Action(**raw)).success:
                raise ValueError("Illegal expert action")
            pre_state_count += 1
        result = evaluate(initial, task, row["actions"])
        if not result.success:
            raise ValueError("Invalid label: " + result.reason)
        if result.boundaries != row["expert_metadata"]["subtasks"]:
            raise ValueError("Expert metadata mismatch")
        actual_answers[row["sample_id"]] = [b["resolved"] for b in result.boundaries]
        if digest(initial) != before:
            raise ValueError("Mutated initial input")
        expected_difficulty = difficulty(task, initial, result.boundaries, pre_states, row["generation_metadata"])
        if row["difficulty"] != expected_difficulty:
            raise ValueError("Difficulty metadata mismatch")
        if row["pair_id"]:
            pairs[row["pair_id"]].append(row)
        elif row["counterfactual_type"] is not None or row["environment_metadata"]["changes"]:
            raise ValueError("Unpaired counterfactual")
        st = stats.setdefault(split, {"count": 0, "operations": Counter(), "task_types": Counter(), "num_subtasks": Counter(),
            "selector_modes": Counter(), "word_counts": [], "character_counts": [], "action_counts": [],
            "vocabulary": Counter(), "layouts": Counter(), "occupied_boxes": Counter(), "empty_boxes": Counter(),
            "objects_in_boxes": Counter(), "total_boxes": 0, "total_occupied_boxes": 0,
            "reasoning": Counter(), "difficulty_lengths": Counter(), "duplicate_attribute_scenes": 0,
            "dynamic_reference_samples": 0, "has_coordinate_samples": 0, "grasp_followed_by_operations": Counter(),
            "disambiguation": Counter(), "selector_events": 0, "ambiguous_selector_events": 0,
            "reference_selectors": 0, "coordinate_references": 0, "top_level_selector_events": 0,
            "top_level_coordinate_disambiguations": 0, "coordinate_disambiguation_samples": 0,
            "object_colors": Counter(), "object_shapes": Counter(), "container_colors": Counter(),
            "template_families": Counter(), "pair_types": Counter()})
        st["count"] += 1
        st["operations"].update(t.operation for t in task.subtasks)
        st["task_types"][row["task_type"]] += 1
        st["num_subtasks"][n] += 1
        st["selector_modes"].update(s.mode for s in all_selectors(task))
        st["word_counts"].append(len(words(row["instruction"])))
        st["character_counts"].append(len(row["instruction"]))
        st["action_counts"].append(len(row["actions"]))
        st["vocabulary"].update(words(row["instruction"]))
        st["layouts"][layout] += 1
        occupied = sum(c["occupied"] for c in initial["containers"])
        st["occupied_boxes"][occupied] += 1
        st["empty_boxes"][len(initial["containers"])-occupied] += 1
        st["objects_in_boxes"][sum(o["container_id"] is not None for o in initial["objects"])] += 1
        st["total_boxes"] += len(initial["containers"])
        st["total_occupied_boxes"] += occupied
        st["reasoning"].update(row["difficulty"]["reasoning"])
        st["difficulty_lengths"][row["difficulty"]["length"]] += 1
        for flag, key in (("duplicate_attributes", "duplicate_attribute_scenes"), ("dynamic_reference", "dynamic_reference_samples"), ("has_coordinate", "has_coordinate_samples")):
            st[key] += row["difficulty"][flag]
        st["coordinate_disambiguation_samples"] += row["difficulty"]["coordinate_disambiguation"]
        for a, b in zip(task.subtasks, task.subtasks[1:]):
            if a.operation == "GRASP":
                st["grasp_followed_by_operations"][b.operation] += 1
        for s in all_selectors(task):
            if s.reference:
                st["reference_selectors"] += 1
                st["coordinate_references"] += s.reference.position is not None
        for record in row["generation_metadata"].get("disambiguation", []):
            st["selector_events"] += 1
            if record["role"] != "reference":
                st["top_level_selector_events"] += 1
                st["top_level_coordinate_disambiguations"] += "coordinate" in record["strategy"]
            original, final = Selector.from_dict(record["original"]), Selector.from_dict(record["final"])
            boundary = result.boundaries[record["subtask_index"]]
            at_start = restore_state(pre_states[boundary["action_start"]])
            original_ids = {e.id for e in candidates(at_start, original)}
            if resolve(at_start, final) not in original_ids:
                raise ValueError("Disambiguation changed original ranked answer")
            if record["strategy"] != "none":
                st["ambiguous_selector_events"] += 1
                st["disambiguation"].update(record["strategy"].split("+"))
        for collection, field, key in (("objects", "color", "object_colors"), ("objects", "shape", "object_shapes"), ("containers", "color", "container_colors")):
            st[key].update(e[field] for e in initial[collection])
        st["template_families"].update(row["template_family_ids"])
        if row["pair_id"]:
            st["pair_types"][row["counterfactual_type"]] += 1
    pair_counts = defaultdict(Counter)
    for pair_id, rows in pairs.items():
        if len(rows) != 2 or len({r["split"] for r in rows}) != 1 or len({r["scene_group_id"] for r in rows}) != 1:
            raise ValueError("Counterfactual pair split/group leakage")
        a, b = rows
        kind = a["counterfactual_type"]
        if kind != b["counterfactual_type"] or kind not in config["counterfactual_pairs"]:
            raise ValueError("Invalid pair type")
        if actual_answers[a["sample_id"]] == actual_answers[b["sample_id"]] or a["actions"] == b["actions"]:
            raise ValueError("Counterfactual answers unchanged")
        same_state = state_hash(a["initial_state"]) == state_hash(b["initial_state"])
        changes = b["environment_metadata"]["changes"]
        if a["environment_metadata"]["changes"]:
            raise ValueError("Counterfactual base must be unmodified")
        if kind != "language":
            if a["instruction"] != b["instruction"] or a["task"] != b["task"] or same_state or not changes:
                raise ValueError("Invalid same-instruction pair")
            fields = Counter(c["field"] for c in changes)
            expected = {"position": {"position": 2}, "color": {"color": 2},
                        "occupancy": {"position": 1, "container_id": 1, "object_ids": 2}}[kind]
            if fields != expected:
                raise ValueError("Counterfactual intervention type mismatch")
            if kind in {"position", "color"}:
                if changes[0]["before"] != changes[1]["after"] or changes[1]["before"] != changes[0]["after"]:
                    raise ValueError("Counterfactual must swap two values")
            if kind == "occupancy":
                answer_a, answer_b = actual_answers[a["sample_id"]][0], actual_answers[b["sample_id"]][0]
                if answer_a["target"] != answer_b["target"] or answer_a["destination"] == answer_b["destination"]:
                    raise ValueError("Occupancy pair must change only destination answer")
        elif not same_state or a["instruction"] == b["instruction"] or a["task"] == b["task"] or changes:
            raise ValueError("Invalid same-environment pair")
        pair_counts[a["split"]][kind] += 1
    train_words = set(stats["train"]["vocabulary"])
    for split, spec in config["splits"].items():
        if stats.get(split, {}).get("count") != spec["count"]:
            raise ValueError("Wrong sample count: " + split)
        default = config["counterfactual_pairs"] if split in config["counterfactual_splits"] else {}
        required = (pair_quotas or {}).get(split, default)
        if dict(pair_counts[split]) != required:
            raise ValueError("Wrong counterfactual pair count")
        st = stats[split]
        for key in ("word_counts", "character_counts", "action_counts"):
            st[key+"_summary"] = summary(st[key])
        vocab = st["vocabulary"]
        st["vocabulary_size"] = len(vocab)
        st["vocabulary_type_coverage"] = len(set(vocab) & train_words)/len(vocab)
        st["vocabulary_occurrence_coverage"] = sum(v for k, v in vocab.items() if k in train_words)/sum(vocab.values())
        st["unseen_words"] = sorted(set(vocab)-train_words)
        st["initial_box_occupancy_rate"] = st["total_occupied_boxes"]/st["total_boxes"]
        st["disambiguation_rates_per_ambiguous_selector"] = {key: st["disambiguation"][key]/max(1, st["ambiguous_selector_events"]) for key in ("attribute", "geometry", "state", "coordinate")}
        st["coordinate_disambiguation_rate_per_top_level_selector"] = st["top_level_coordinate_disambiguations"]/max(1, st["top_level_selector_events"])
    for operation, mode in heldout:
        if not any(op == operation for op, _ in observed_pairs["train"]) or not any(m == mode for _, m in observed_pairs["train"]):
            raise ValueError("Composition primitives missing from training")
    return {"splits": stats, "replay_total": len(samples), "replay_successes": len(samples), "expert_success_rate": 1.0,
            "verified_pre_action_states": pre_state_count, "scene_groups": len(groups), "unique_environments": len(states),
            "intentional_environment_reuses": len(samples)-len(states), "duplicate_samples": 0,
            "cross_split_environment_leaks": 0, "scene_group_leaks": 0, "future_state_leaks": 0,
            "counterfactual_pairs": {k: dict(v) for k, v in pair_counts.items()},
            "unique_instructions": len({s["instruction"] for s in samples})}


def matched_controls(samples):
    available = [s for s in samples if s["split"] == "test_id"]
    matches = []
    for row in (s for s in samples if s["split"] == "test_composition"):
        operations = Counter(t["operation"] for t in row["task"]["subtasks"])
        eligible = [s for s in available if s["num_subtasks"] == row["num_subtasks"] and Counter(t["operation"] for t in s["task"]["subtasks"]) == operations]
        if eligible:
            other = min(eligible, key=lambda s: abs(len(words(s["instruction"]))-len(words(row["instruction"]))))
            matches.append({"heldout_sample_id": row["sample_id"], "control_sample_id": other["sample_id"],
                            "word_count_difference": len(words(row["instruction"]))-len(words(other["instruction"]))})
            available.remove(other)
    return {"rule": "exact subtask count and operation multiset; nearest word count; without replacement",
            "requested": sum(s["split"] == "test_composition" for s in samples), "matched": len(matches),
            "unmatched": sum(s["split"] == "test_composition" for s in samples)-len(matches), "pairs": matches}


def effective_lines(source):
    excluded = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            excluded.update(range(node.lineno, node.end_lineno+1))
    return sum(bool(line.strip()) and not line.lstrip().startswith("#") and index not in excluded
               for index, line in enumerate(source.splitlines(), 1))


def plots(stats, output, samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from environment.visualizer import draw_environment, save_figure
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    names = list(stats["splits"])
    labels = [n.replace("test_", "T-").replace("validation", "Val").replace("train", "Train") for n in names]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, key, title in ((axes[0, 0], "word_counts", "English instruction words"), (axes[0, 1], "action_counts", "High-level actions (including EOS)")):
        ax.boxplot([stats["splits"][n][key] for n in names], tick_labels=labels, showfliers=False)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
    bottoms = np.zeros(len(names))
    for op, color in zip(("MOVE", "GRASP", "PICK_AND_PLACE", "RETURN"), ("#277da8", "#35966c", "#9063b5", "#e5b52e")):
        values = np.array([stats["splits"][n]["operations"].get(op, 0)/sum(stats["splits"][n]["operations"].values()) for n in names])
        axes[1, 0].bar(labels, values, bottom=bottoms, label=op, color=color)
        bottoms += values
    axes[1, 0].tick_params(axis="x", rotation=35)
    axes[1, 0].set_title("Operation proportions")
    axes[1, 0].legend(ncol=2, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    modes = sorted(set().union(*(stats["splits"][n]["selector_modes"] for n in names)))
    matrix = [[stats["splits"][n]["selector_modes"].get(m, 0)/sum(stats["splits"][n]["selector_modes"].values()) for m in modes] for n in names]
    heatmap = axes[1, 1].imshow(matrix, aspect="auto", cmap="Blues", vmin=0)
    fig.colorbar(heatmap, ax=axes[1, 1], label="Fraction of selectors", shrink=0.8)
    axes[1, 1].set_xticks(range(len(modes)), modes, rotation=65, ha="right", fontsize=6)
    axes[1, 1].set_yticks(range(len(labels)), labels)
    axes[1, 1].set_title("Selector proportions (including references)")
    save_figure(fig, output / "distributions")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    st = stats["splits"]["train"]
    keys = ["attribute", "geometry", "state", "coordinate"]
    axes[0].bar(keys, [st["disambiguation"].get(k, 0) / max(1, st["ambiguous_selector_events"]) for k in keys], color="#277da8")
    axes[0].set(title="Disambiguation methods (can overlap)", ylabel="Fraction of ambiguous selectors")
    occupancy = st["occupied_boxes"]
    axes[1].bar([str(k) for k in sorted(occupancy)], [occupancy[k]/st["count"] for k in sorted(occupancy)], color="#35966c")
    axes[1].set(title="Initial occupied boxes per training sample", xlabel="Number of occupied boxes", ylabel="Fraction of samples")
    save_figure(fig, output / "disambiguation_occupancy")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, layout in zip(axes, ("uniform", "clustered", "separated")):
        env = GridEnvironment.random(seed=42, initial_occupancy_prob=0.35, layout=layout)
        draw_environment(env, ax, title=layout)
    save_figure(fig, output / "layouts")
    fig, axes = plt.subplots(2, 4, figsize=(20, 12), constrained_layout=True)
    import textwrap
    for index, kind in enumerate(("position", "color", "occupancy", "language")):
        selected = next(r for r in samples if r["split"] == "test_counterfactual" and r["counterfactual_type"] == kind)
        rows = [r for r in samples if r["pair_id"] == selected["pair_id"]]
        for variant, row in enumerate(rows):
            ax = axes.flat[2*index+variant]
            env = restore_state(row["initial_state"])
            title = f"{kind.title()} / {'AB'[variant]}\n" + "\n".join(textwrap.wrap(row["instruction"], 38))
            draw_environment(env, ax, title=title)
            target = row["expert_metadata"]["subtasks"][0]["resolved"]["destination" if kind == "occupancy" else "target"]
            ax.scatter(*env.entity(target).position, s=450, facecolors="none", edgecolors="#d1495b", linewidths=2, zorder=10)
    legend = axes.flat[0].get_legend()
    handles, labels = legend.legend_handles, [text.get_text() for text in legend.get_texts()]
    for ax in axes.flat:
        ax.get_legend().remove()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=7, frameon=False)
    save_figure(fig, output / "counterfactuals")


def examples(samples, output):
    output.mkdir(parents=True, exist_ok=True)
    selected, covered = [], set()
    # Reserve all four complete pairs, then cover semantic features and test splits.
    for kind in ("position", "color", "occupancy", "language"):
        pair = next(r["pair_id"] for r in samples if r["split"] == "test_counterfactual" and r["counterfactual_type"] == kind)
        selected.extend(r for r in samples if r["pair_id"] == pair)
    for row in samples:
        if row["pair_id"]:
            continue
        task = Task.from_dict(row["task"])
        selectors = list(all_selectors(task))
        keys = {"split:"+row["split"], "type:"+row["task_type"]}
        keys.update(row["difficulty"]["reasoning"])
        keys.update(s.mode for s in selectors if s.mode in {"nearest", "farthest", "nearest_empty"})
        for flag in ("coordinate_disambiguation", "dynamic_reference"):
            if row["difficulty"][flag]:
                keys.add(flag)
        if any(c["occupied"] for c in row["initial_state"]["containers"]):
            keys.add("initial_occupancy")
        for a, b in zip(task.subtasks, task.subtasks[1:]):
            if a.operation == "GRASP":
                keys.add("grasp_then_"+b.operation)
        if keys-covered:
            selected.append(row)
            covered.update(keys)
    for row in samples:
        if len(selected) >= 28:
            break
        if not row["pair_id"] and row not in selected:
            selected.append(row)
    if not 24 <= len(selected) <= 32:
        raise ValueError("Representative examples exceeded compact coverage budget")
    lines = ["# 正式数据代表样例", "", "坐标 x 向右、y 向上。距离按子任务开始状态计算；搬运两目标同时确定。", ""]
    for row in selected:
        initial = row["initial_state"]
        objects = [{k: o[k] for k in ("id", "color", "shape", "position", "container_id")} for o in initial["objects"]]
        boxes = [{k: c[k] for k in ("id", "color", "position", "object_ids")} for c in initial["containers"]]
        compact = {"size": [initial["width"], initial["height"]], "robot": initial["robot"]["position"],
                   "objects": objects, "boxes": boxes, "obstacles": initial["obstacles"]}
        actions = " → ".join(str(Action(**a)) for a in row["actions"])
        lines.extend([f"## {row['sample_id']}", "", row["instruction"], "",
                      f"反事实类型：{row['counterfactual_type']}；配对：{row['pair_id']}。" if row["pair_id"] else f"任务类型：{row['task_type']}。",
                      "", "初始空手；起点等于机器人位置；容器容量为 1。", "```json", json.dumps(compact), "```", "", actions, ""])
    (output / "dataset_examples.md").write_text("\n".join(lines), encoding="utf-8")
    return len(selected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--data")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()
    config = load_config(args.config)
    data, output = Path(args.data or config["output_dir"]), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    samples = list(read_samples(data, config))
    stats = audit(samples, config)
    stats["audit_seconds"] = time.perf_counter()-started
    stats["generation"] = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for split, fingerprint in stats["generation"]["file_hashes"].items():
        if hashlib.sha256((data / f"{split}.jsonl").read_bytes()).hexdigest() != fingerprint:
            raise ValueError("JSONL modified since generation")
    if stats["generation"]["version"] != "V3" or stats["generation"]["config"] != config:
        raise ValueError("Manifest configuration mismatch")
    controls = matched_controls(samples)
    (output / "composition_controls.json").write_text(json.dumps(controls, indent=2), encoding="utf-8")
    stats["composition_controls"] = {k: v for k, v in controls.items() if k != "pairs"}
    control_ids = {p["control_sample_id"] for p in controls["pairs"]}
    (output / "composition_controls.jsonl").write_text("".join(json.dumps(row)+"\n" for row in samples if row["sample_id"] in control_ids), encoding="utf-8")
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plots(stats, figures, samples)
    stats["example_count"] = examples(samples, output / "examples")
    stats["code_lines_after"] = {p.as_posix(): effective_lines(p.read_text(encoding="utf-8")) for folder in ("environment", "dataset") for p in sorted(Path(folder).glob("*.py"))}
    (output / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in {"splits", "generation", "code_lines_after"}}, indent=2))


if __name__ == "__main__":
    main()
