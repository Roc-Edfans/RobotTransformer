"""共享推理、Teacher Forcing 指标、物理回放与独立任务评分。"""
import argparse
import copy
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time
import torch
from dataset.state_codec import model_input, restore_state
from dataset.task import Task
from dataset.task_evaluator import evaluate as evaluate_task
from environment import Action, execute
from learning.data import load_splits, make_loader, batch_logits, token_loss, source_padding_mask
from learning.tokenizer import Tokenizer, ACTION_TOKENS, ids_to_actions
from models import build_model


@torch.no_grad()
def teacher_metrics(model, loader):
    """在专家前缀下统计非 PAD 位置的损失、动作准确率与给定类型的实体准确率。"""
    model.eval()
    loss, correct, count = 0., 0, 0
    by_type = defaultdict(lambda: [0, 0])
    type_correct = entity_correct = entity_count = 0
    for batch in loader:
        logits = batch_logits(model, batch)
        target = batch["target_ids"]
        loss += token_loss(logits, target, getattr(model, "returns_log_probs", False)).item()
        correct += ((logits.argmax(-1) == target) & target.ne(0)).sum().item()
        count += target.ne(0).sum().item()
        prediction = logits.argmax(-1)
        ranges = [(2,12),(12,18),(18,19),(19,20),(20,21)]
        type_scores = torch.stack([logits[...,a:b].logsumexp(-1) for a,b in ranges],-1)
        for kind,(a,b) in enumerate(ranges):
            mask = target.ge(a) & target.lt(b)
            type_correct += (type_scores.argmax(-1).eq(kind) & mask).sum().item()
            if kind < 2:
                entity_correct += ((logits[...,a:b].argmax(-1)+a).eq(target) & mask).sum().item()
                entity_count += mask.sum().item()
        for idx, token in enumerate(ACTION_TOKENS[2:], 2):
            selected = target.eq(idx)
            kind = token.split('_')[0]
            by_type[kind][0] += (prediction.eq(target) & selected).sum().item()
            by_type[kind][1] += selected.sum().item()
    return {"loss": loss / count, "token_accuracy": correct / count, "tokens": count,
            "action_type_accuracy": type_correct/count,
            "entity_accuracy_given_gold_type": entity_correct/entity_count if entity_count else None,
            "entity_action_tokens": entity_count,
            "by_action_type": {k: {"correct": a, "count": b, "accuracy": a/b if b else None} for k,(a,b) in by_type.items()}}


def predict(model, tokenizer, sample, max_steps=32, *, feedback=True):
    # This boundary is independently usable without actions/task/metadata.
    """从观测白名单预测动作。静态模型用一次编码的贪心解码，M6 使用仿真闭环。"""
    if getattr(model, 'uses_state_feedback', False):
        from learning.feedback import rollout
        return rollout(model, tokenizer, sample['instruction'], sample['initial_state'], max_steps, feedback=feedback)
    src = torch.tensor([tokenizer.encode(model_input(sample))], dtype=torch.float32 if tokenizer.uses_entity_rows else torch.long)
    return ids_to_actions(model.greedy_decode(src, source_padding_mask(src), max_steps)[0].tolist())


def physical_replay(state, actions, keep_trace=False):
    """在独立环境回放预测，统计实际尝试与非法动作，必要时返回轨迹。"""
    env, trace, attempted, illegal = restore_state(state), [], 0, 0
    for raw in actions:
        result = execute(env, Action(**raw))
        attempted += 1
        if keep_trace:
            trace.append({"action": raw, "success": result.success, "reason": result.reason,
                          "state": env.snapshot(), "path": result.path})
        if not result.success:
            illegal += 1
            break
        if env.terminated:
            break
    return attempted, illegal, trace


def group_labels(sample):
    labels = [f"subtasks_{sample['num_subtasks']}"]
    selectors = [sub.get(role) for sub in sample['task']['subtasks'] for role in ('target','destination') if sub.get(role)]
    if selectors and all(s['mode'] in {'attribute','color','shape','color_shape'} and s.get('position') is None and s.get('reference') is None and s.get('occupied') is None for s in selectors):
        labels.append('pure_attribute')
    labels.append('single_subtask' if sample['num_subtasks'] == 1 else 'compound')
    difficulty = sample["difficulty"]
    labels += [f"reasoning_{x}" for x in difficulty["reasoning"]]
    labels += [k for k in ("has_coordinate", "container_state_reasoning", "dynamic_reference",
                           "duplicate_attributes") if difficulty[k]]
    def modes(selector):
        if not selector:
            return set()
        return {selector["mode"]} | modes(selector.get("reference"))
    selected_modes = set()
    for sub in sample["task"]["subtasks"]:
        selected_modes |= modes(sub.get("target")) | modes(sub.get("destination"))
    if selected_modes & {"nearest", "nearest_empty", "farthest"}:
        labels.append("distance")
    if any(m.startswith("relative_") for m in selected_modes):
        labels.append("relative_spatial")
    if sample.get("counterfactual_type"):
        labels.append("counterfactual_" + sample["counterfactual_type"])
    return labels


def summarize(records):
    n = len(records)
    groups, pairs = defaultdict(list), defaultdict(list)
    for r in records:
        for label in r["groups"]:
            groups[label].append(r)
        if r["pair_id"]:
            pairs[r["pair_id"]].append(r)
    def pair_stat(items):
        incomplete = sum(len(p) != 2 for p in items)
        items = [p for p in items if len(p) == 2]
        return {"pairs": len(items), "incomplete_pairs": incomplete,
                "prediction_change_rate": sum(p[0]['predicted_actions'] != p[1]['predicted_actions'] for p in items)/len(items) if items else None,
                "success_rate": sum(all(r["success"] for r in p) for p in items)/len(items) if items else None}
    attempted = sum(r["attempted_actions"] for r in records)
    return {"samples": n, "exact_match": sum(r["exact_match"] for r in records)/n,
            **{key: sum(r[key] for r in records if r[key] is not None)/sum(r[key] is not None for r in records) if any(r[key] is not None for r in records) else None for key in ('first_action_accuracy','first_entity_accuracy','action_types_accuracy','length_accuracy','random_entity_reference')},
            "first_entity_samples": sum(r['first_entity_accuracy'] is not None for r in records),
            "task_success_rate": sum(r["success"] for r in records)/n,
            "completed_subtask_rate": sum(r["completed_subtasks"] for r in records)/sum(r["num_subtasks"] for r in records),
            "illegal_action_rate": sum(r["illegal_actions"] for r in records)/attempted if attempted else None,
            "attempted_actions": attempted, "illegal_actions": sum(r["illegal_actions"] for r in records),
            "illegal_sequence_rate": sum(r["illegal_actions"] > 0 for r in records)/n,
            "eos_completion_rate": sum(r["eos"] for r in records)/n,
            "inference_mean_ms": statistics.mean(r["inference_ms"] for r in records),
            "inference_median_ms": statistics.median(r["inference_ms"] for r in records),
            "reasons": dict(Counter(r["reason"] for r in records)),
            "failure_tags": dict(Counter(t for r in records for t in r["failure_tags"])),
            "groups": {k: {"samples": len(v), "task_success_rate": sum(r["success"] for r in v)/len(v),
                            "exact_match": sum(r["exact_match"] for r in v)/len(v)} for k, v in sorted(groups.items())},
            "counterfactual_pairs": {"all": pair_stat(list(pairs.values())),
                **{k: pair_stat([p for p in pairs.values() if p[0]["counterfactual_type"] == k])
                   for k in ("position", "color", "occupancy", "language")}}}


def evaluate_samples(model, tokenizer, samples, max_steps=32, *, feedback=True):
    model.eval()
    records = []
    for s in samples:
        start = time.perf_counter()
        actions = predict(model, tokenizer, s, max_steps, feedback=feedback)
        elapsed = (time.perf_counter() - start) * 1000
        records.append(prediction_record(s, actions, elapsed))
    return summarize(records), records


def prediction_record(s, actions, elapsed):
    """Score an already produced sequence with the common validation protocol."""
    result = evaluate_task(s["initial_state"], Task.from_dict(s["task"]), actions)
    attempted, illegal, _ = physical_replay(s["initial_state"], actions)
    tags = []
    if not result.success:
        if result.reason == "PREMATURE_EOS":
            tags.append("early_eos")
        if result.reason.startswith("ILLEGAL_"):
            tags.append("physical_illegal_at_semantic_stop")
        if s["num_subtasks"] >= 4 and result.completed_subtasks < s["num_subtasks"]:
            tags.append("long_task_incomplete")
        if s["difficulty"]["dynamic_reference"]:
            tags.append("failure_on_dynamic_reference_sample")
        # Descriptive label-aligned mismatches, not claims about causal attribution.
        for pred, ref in zip(actions, s["actions"]):
            if pred["name"] != ref["name"]:
                tags.append("action_order_mismatch")
            elif pred["entity_id"] != ref["entity_id"]:
                tags.append("container_id_mismatch" if str(ref["entity_id"]).startswith("container") else "object_id_mismatch")
        if any(a == b for a, b in zip(actions, actions[1:])):
            tags.append("consecutive_repeated_action")
    return {"sample_id": s["sample_id"], "split": s["split"], "predicted_actions": actions,
            **sequence_diagnostics(s, actions),
            "exact_match": actions == s["actions"], "success": result.success,
            "reason": result.reason, "completed_subtasks": result.completed_subtasks,
            "num_subtasks": s["num_subtasks"], "attempted_actions": attempted,
            "illegal_actions": illegal, "eos": bool(actions and actions[-1]["name"] == "EOS"),
            "inference_ms": elapsed, "groups": group_labels(s), "failure_tags": sorted(set(tags)),
            "pair_id": s.get("pair_id"), "counterfactual_type": s.get("counterfactual_type")}


def sequence_diagnostics(sample, actions):
    reference = sample['actions']
    target = next((a['entity_id'] for a in reference if a.get('entity_id')), None)
    predicted = next((a['entity_id'] for a in actions if a.get('entity_id')), None)
    count = len(sample['initial_state']['objects' if target.startswith('object_') else 'containers']) if target else 0
    return {'first_action_accuracy': bool(actions and actions[0] == reference[0]),
            'first_entity_accuracy': predicted == target if target else None,
            'random_entity_reference': 1/count if count else None,
            'action_types_accuracy': [a['name'] for a in actions] == [a['name'] for a in reference],
            'length_accuracy': len(actions) == len(reference)}


def load_checkpoint(path):
    """用保存的配置与词表重建模型，严格匹配参数名及形状后切换到 eval。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["implementation"] != "handwritten_postnorm_v1":
        raise ValueError("Not a handwritten Transformer checkpoint")
    tokenizer = Tokenizer(checkpoint["vocabulary"], checkpoint["config"].get("architecture", "m2"))
    if checkpoint["action_tokens"] != ACTION_TOKENS:
        raise ValueError("Action vocabulary mismatch")
    model = build_model(tokenizer, checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, tokenizer, checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/baseline_best.pt")
    args = parser.parse_args()
    model, tokenizer, checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint["config"]
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(config["interop_threads"])
    splits = load_splits(config["data_dir"], config.get("splits"), config.get("train_file"))
    output = Path(config["output_dir"])
    metrics = {"parameters": sum(p.numel() for p in model.parameters()), "checkpoint_epoch": checkpoint["epoch"],
               "config": config, "timing_protocol": "batch=1, wall time includes whitelist, serialization, encode and greedy decode; excludes evaluator; one warmup",
               "splits": {}, "token_statistics": {k: tokenizer.statistics(v) for k, v in splits.items()}}
    metrics["training"] = json.loads((output / "training_summary.json").read_text())
    predict(model, tokenizer, splits["train"][0], config["max_decode_steps"])
    examples = []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for name, samples in splits.items():
            if getattr(model, 'uses_state_feedback', False):
                from learning.feedback import feedback_loader
                loader = feedback_loader(samples, tokenizer, config['batch_size'], training=False, seed=config['seed'])
            else:
                loader = make_loader(samples, tokenizer, config['batch_size'])
            tf = teacher_metrics(model, loader)
            ar, records = evaluate_samples(model, tokenizer, samples, config["max_decode_steps"])
            metrics["splits"][name] = {"teacher_forced": tf, "autoregressive": ar}
            for r in records:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
            # At most two compact cases per split; preserve detailed traces separately.
            for success in (True, False):
                found = next(((s, r) for s, r in zip(samples, records) if r["success"] == success), None)
                if found:
                    s, r = found
                    ev = evaluate_task(s["initial_state"], Task.from_dict(s["task"]), r["predicted_actions"], keep_trace=True)
                    _, _, trace = physical_replay(s["initial_state"], r["predicted_actions"], True)
                    examples.append({"sample_id": s["sample_id"], "split": name, "instruction": s["instruction"],
                                     "initial_state": s["initial_state"], "expert_actions": s["actions"],
                                     "prediction": r, "evaluation": asdict(ev), "physical_trace": trace})
            print(f"{name}: TF={tf['token_accuracy']:.4f} EM={ar['exact_match']:.4f} TSR={ar['task_success_rate']:.4f}", flush=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    sections = ["# 基线代表案例", "完整初始状态、语义及物理执行轨迹见 examples.json；全量紧凑预测见 predictions.jsonl。"]
    for e in examples:
        sections += [f"\n## {e['sample_id']} ({e['split']})", e["instruction"],
                     "专家：`" + str(e["expert_actions"]) + "`", "预测：`" + str(e["prediction"]["predicted_actions"]) + "`",
                     f"结果：{e['evaluation']['reason']}；完成 {e['evaluation']['completed_subtasks']} 个子任务。",
                     f"机器人：{e['initial_state']['robot']}；物体与容器：`{e['initial_state']['objects']} {e['initial_state']['containers']}`"]
    (output / "examples.md").write_text("\n\n".join(sections), encoding="utf-8")


def permutation_diagnostics(model, tokenizer, samples, records, max_steps=32, *, feedback=True):
    """置换实体 ID 并保持物理场景，比较预测是否按同样的 ID 映射变化。"""
    changed = equivariant = success = 0
    for sample, record in zip(samples, records):
        altered = copy.deepcopy(sample)
        state = altered['initial_state']
        mapping = {}
        for collection in ('objects', 'containers'):
            ids = sorted(entity['id'] for entity in state[collection])
            mapping.update(dict(zip(ids, ids[1:] + ids[:1])))
        for obj in state['objects']:
            obj['id'] = mapping[obj['id']]
            obj['container_id'] = mapping.get(obj['container_id'], obj['container_id'])
        for box in state['containers']:
            box['id'] = mapping[box['id']]
            box['object_ids'] = [mapping[item] for item in box['object_ids']]
        state['robot']['holding'] = mapping.get(state['robot']['holding'], state['robot']['holding'])
        state['interaction_target'] = mapping.get(state['interaction_target'], state['interaction_target'])
        for action in altered['actions']:
            action['entity_id'] = mapping.get(action['entity_id'], action['entity_id'])
        task = Task.from_dict(altered['task'])
        assert evaluate_task(state, task, altered['actions']).success

        prediction = predict(model, tokenizer, altered, max_steps, feedback=feedback)
        original = record['predicted_actions']
        expected = [dict(action, entity_id=mapping.get(action['entity_id'], action['entity_id']))
                    for action in original]
        changed += prediction != original
        equivariant += prediction == expected
        success += evaluate_task(state, task, prediction).success
    return {'samples': len(samples), 'labels_semantically_verified': len(samples),
            'prediction_change_rate': changed / len(samples),
            'equivariance_rate': equivariant / len(samples), 'task_success_rate': success / len(samples)}


if __name__ == "__main__":
    main()
