"""按冻结 split、场景种子和反事实配额生成专家样本。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import time
import numpy as np
from environment import GridEnvironment
from .expert_planner import plan
from .language_generator import generate_language, render_recorded_templates
from .split_manager import load_config, environment_parameters, families_for
from .state_codec import observation, digest, state_hash, dynamic_state
from .task_generator import generate_task, difficulty
from .task_evaluator import evaluate
from .task import TaskError
from .counterfactual import make_pair


def build_sample(env, task, rng, config, split, seed, group_id, layout, changes, generation):
    """在初始环境副本规划动作并独立评分，记录指令、动作前状态和审计字段。"""
    initial = observation(env)
    initial_digest = digest(initial)
    pre_states = []
    actions, metadata = plan(env, task, pre_states)
    result = evaluate(initial, task, actions)
    if not result.success or result.boundaries != metadata["subtasks"]:
        raise TaskError("EVALUATION_" + result.reason)
    if digest(initial) != initial_digest or observation(env) != initial:
        raise RuntimeError("Initial state mutated")
    language = generate_language(task, rng, families_for(config, split))
    return {"sample_id": "", "scene_group_id": group_id, "environment_seed": seed,
            "environment_metadata": {"layout": layout, "changes": changes},
            "instruction": language.instruction, "initial_state": initial, "task": task.to_dict(), "actions": actions,
            "action_states_format": "dynamic", "action_states": [dynamic_state(s) for s in pre_states],
            "task_type": task.subtasks[0].operation if len(task.subtasks) == 1 else "COMPOSITE",
            "num_subtasks": len(task.subtasks), "template_ids": language.template_ids,
            "template_family_ids": language.template_family_ids, "split": split,
            "expert_metadata": metadata, "generation_metadata": generation,
            "difficulty": difficulty(task, initial, metadata["subtasks"], pre_states, generation),
            "pair_id": None, "counterfactual_type": None}


def generate(config, output=None, *, blocked_samples=(), sample_id_start=0, pair_id_start=0):
    """逐场景接受样本，检测重复初态及指令，保存 JSONL 和内容哈希。"""
    output = Path(output or config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    stats = {"version": "V3", "seed": config["seed"], "config": config,
             "python": platform.python_version(), "numpy": np.__version__, "splits": {}}
    seen_inputs = {digest([row['initial_state'], row['instruction']]) for row in blocked_samples}
    state_groups = {state_hash(row['initial_state']): row['scene_group_id'] for row in blocked_samples}
    for split, spec in config["splits"].items():
        schedule = [kind for kind, count in config["counterfactual_pairs"].items() for _ in range(count)] if split in config["counterfactual_splits"] else []
        accepted, attempts, pairs = 0, 0, 0
        reasons, proposals, pair_counts = Counter(), Counter(), Counter()
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            while accepted < spec["count"] and attempts < spec["count"]*config["max_attempts_per_sample"]:
                seed = spec["seed_start"] + attempts
                group_id = f"scene_{seed}"
                attempts += 1
                rng = random.Random(config["seed"] + seed)
                pair_type = schedule[pairs] if pairs < len(schedule) else None
                layout = config["heldout_layout"] if split == "test_layout" else rng.choice(config["train_layouts"])
                try:
                    try:
                        env = GridEnvironment.random(seed=seed, layout=layout, **environment_parameters(config, split))
                    except ValueError as error:
                        raise TaskError("ENVIRONMENT_GENERATION_FAILED") from error
                    rows = []
                    if pair_type:
                        pair = make_pair(env, pair_type, rng)
                        for variant_env, task, changes in pair:
                            rows.append(build_sample(variant_env, task, rng, config, split, seed, group_id, layout, changes, {}))
                        for row, (_, task, _) in zip(rows, pair):
                            row["template_ids"] = rows[0]["template_ids"]
                            row["template_family_ids"] = rows[0]["template_family_ids"]
                            row["instruction"] = render_recorded_templates(task, row["template_ids"], row["template_family_ids"])
                            row["pair_id"] = f"{split}_pair_{pair_id_start + pairs:03d}"
                            row["counterfactual_type"] = pair_type
                        if rows[0]["actions"] == rows[1]["actions"]:
                            raise TaskError("COUNTERFACTUAL_SAME_ACTIONS")
                    else:
                        for _ in range(min(config["samples_per_scene"], spec["count"]-accepted)):
                            generation = {}
                            task = generate_task(env, rng, config, split, generation)
                            proposals.update(generation["rejected_selector_proposals"])
                            rows.append(build_sample(env, task, rng, config, split, seed, group_id, layout, [], generation))
                    fingerprints = [digest([r["initial_state"], r["instruction"]]) for r in rows]
                    if len(set(fingerprints)) != len(rows) or any(f in seen_inputs for f in fingerprints):
                        raise TaskError("DUPLICATE_INPUT")
                    for row in rows:
                        h = state_hash(row["initial_state"])
                        if h in state_groups and state_groups[h] != group_id:
                            raise TaskError("ENVIRONMENT_GROUP_COLLISION")
                    for row, fingerprint in zip(rows, fingerprints):
                        row["sample_id"] = f"{split}_{sample_id_start + accepted:05d}"
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        seen_inputs.add(fingerprint)
                        state_groups[state_hash(row["initial_state"])] = group_id
                        accepted += 1
                    if pair_type:
                        pair_counts[pair_type] += 1
                        pairs += 1
                except TaskError as error:
                    reasons[error.reason] += 1
        rejected = sum(reasons.values())
        stats["splits"][split] = {"accepted": accepted, "scene_attempts": attempts, "rejected_scenes": rejected,
                                  "rejection_rate": rejected/attempts, "rejections": dict(reasons),
                                  "rejected_selector_proposals": dict(proposals), "counterfactual_pairs": dict(pair_counts)}
        print(f"{split}: {accepted}/{spec['count']} samples, {pairs} pairs, {rejected}/{attempts} rejected scenes", flush=True)
        if accepted != spec["count"] or pairs != len(schedule):
            raise RuntimeError(f"Generation budget exhausted: {split}: {stats['splits'][split]}")
    stats["generation_seconds"] = time.perf_counter()-start
    stats["file_hashes"] = {split: hashlib.sha256((output / f"{split}.jsonl").read_bytes()).hexdigest() for split in config["splits"]}
    (output / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()
    generate(load_config(args.config), args.output)


if __name__ == "__main__":
    main()
