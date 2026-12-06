"""共享训练入口。负责损失归一化、优化、验证选优与可恢复权重。"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import numpy as np
import torch
import yaml
from evaluate import teacher_metrics, evaluate_samples, group_labels, load_checkpoint
from learning.data import load_splits, make_loader, batch_logits, token_loss, experiment_tokenizer
from learning.tokenizer import ACTION_TOKENS
from models import build_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path, model, tokenizer, config, epoch):
    save_weights(path, model.state_dict(), tokenizer, config, epoch)


def save_weights(path, weights, tokenizer, config, epoch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"implementation": "handwritten_postnorm_v1", "model": weights,
                "vocabulary": tokenizer.tokens, "token_to_id": tokenizer.token_to_id,
                "action_tokens": ACTION_TOKENS, "config": config, "epoch": epoch}, temporary)
    temporary.replace(path)


def train_epoch(model, loader, optimizer, clip):
    """模型每个 batch 前向和反传，按真实监督 token 数归一化损失，裁剪梯度并记录更新次数。"""
    model.train()
    total_loss, correct, count, steps = 0., 0, 0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = batch_logits(model, batch)
        target = batch["target_ids"]
        n = target.ne(0).sum()
        summed_loss = token_loss(logits, target, getattr(model, "returns_log_probs", False))
        (summed_loss / n).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        total_loss += summed_loss.item()
        correct += ((logits.argmax(-1) == target) & target.ne(0)).sum().item()
        count += n.item()
    return total_loss/count, correct/count, steps


def initialize_feedback(model, tokenizer, config):
    path = Path(config['initial_checkpoint'])
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != config['initial_checkpoint_sha256']:
            raise ValueError('M5-B D5000 initialization checkpoint hash mismatch')
    _, baseline_tokenizer, checkpoint = load_checkpoint(path)
    original = checkpoint['config']
    if (original['architecture'] != 'm5' or original['model'] != config['model'] or not original['model']['bidirectional']
            or original.get('train_file') != config.get('train_file') or baseline_tokenizer.tokens != tokenizer.tokens):
        raise ValueError('M6 must use the original M5-B D5000 architecture, training split, and vocabulary')
    mismatch = model.load_state_dict(checkpoint['model'], strict=False)
    if set(mismatch.missing_keys) != {'state_delta.weight', 'state_delta.bias'} or mismatch.unexpected_keys:
        raise ValueError(f'Unexpected initialization incompatibility: {mismatch}')
    return checkpoint['epoch']


def run_experiment(name, train_samples, validation, tokenizer, config, output, resume=False):
    """运行指定阶段并逐轮提交恢复状态。按验证 TSR、EM、负 NLL 的字典序选择最佳权重。"""
    seed_all(config["seed"])
    model = build_model(tokenizer, config)
    dynamic = getattr(model, 'uses_state_feedback', False)
    if dynamic:
        from learning.feedback import feedback_loader
        if name != 'baseline':
            raise ValueError('M6 trains using sampled expert positions in the baseline experiment')
        initialize_feedback(model, tokenizer, config)
    initial_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **config["scheduler"]) if config.get("scheduler") else None
    if dynamic:
        loader = feedback_loader(train_samples, tokenizer, config['batch_size'], training=True, seed=config['seed'])
        val_loader = feedback_loader(validation, tokenizer, config['batch_size'], training=False, seed=config['seed'])
    else:
        loader = make_loader(train_samples, tokenizer, config['batch_size'], True, config['seed'])
        val_loader = make_loader(validation, tokenizer, config['batch_size'])
    overfit = name == "overfit"
    epochs = config["overfit_epochs"] if overfit else config["max_epochs"]
    interval = config["overfit_eval_interval"] if overfit else config["validation_interval"]
    best, bad_checks, best_epoch = None, 0, None
    history, start = [], time.perf_counter()
    fields = ["epoch", "train_loss", "train_token_accuracy", "validation_loss", "validation_token_accuracy",
              "exact_match", "task_success_rate", "train_seconds", "epoch_seconds", "learning_rate", "next_learning_rate",
              "epoch_optimizer_steps", "optimizer_steps"]
    if dynamic:
        fields.append('sampling')
    history_path = output / ("overfit_history.csv" if overfit else "history.csv")
    first_epoch, previous_seconds = 1, 0.
    best_weights, stop = None, False
    if resume:
        state = torch.load(output / (name + "_last.pt"), map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume configuration differs from saved training configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        loader.generator.set_state(state["loader_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
        first_epoch = state["epoch"] + 1
        best, best_epoch, bad_checks = state["best"], state["best_epoch"], state["bad_checks"]
        if "history" in state:
            history = state["history"]
            stop = state["stopped"]
            best_weights = state["best_weights"]
            if best_weights is not None:
                save_weights(config["checkpoint"], best_weights, tokenizer, config, best_epoch)
        else:
            with history_path.open(newline="", encoding="utf-8") as f:
                history = [{k: ("" if v == "" else int(v) if k == "epoch" or k.endswith("optimizer_steps") else float(v))
                            for k,v in row.items()} for row in csv.DictReader(f)]
        if len(history) != state['epoch'] + int(dynamic):
            raise ValueError("History/checkpoint epoch mismatch; preserve and inspect before resuming")
        previous_seconds = sum(row["epoch_seconds"] for row in history)
        (output / "resume_record.json").write_text(json.dumps({"from_epoch": state["epoch"],
            "optimizer_restored": True, "torch_rng_restored": True, "loader_rng_restored": True,
            "prior_completed_epoch_seconds": previous_seconds}, indent=2))
    elif history_path.exists() and ((output / (name + "_last.pt")).exists() or
                                    len(history_path.read_text(encoding="utf-8").splitlines()) > 1):
        raise FileExistsError(f"Preserving existing run: {history_path}; choose a new output directory")

    def commit(epoch, stopped):
        if not config.get('save_optimizer'):
            return
        temporary = output / (name + '_last.tmp')
        rng_kind, rng_keys, *rng_tail = np.random.get_state()
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'epoch': epoch, 'config': config, 'torch_rng': torch.get_rng_state(),
                    'loader_rng': loader.generator.get_state(), 'python_rng': random.getstate(),
                    'numpy_rng': (rng_kind, rng_keys.tolist(), *rng_tail), 'best': best,
                    'best_epoch': best_epoch, 'bad_checks': bad_checks, 'history': history,
                    'best_weights': best_weights, 'stopped': stopped,
                    'scheduler': scheduler.state_dict() if scheduler else None}, temporary)
        temporary.replace(output / (name + '_last.pt'))

    if dynamic and not resume:
        begin = time.perf_counter()
        tf = teacher_metrics(model, val_loader)
        ar, records = evaluate_samples(model, tokenizer, validation, config['max_decode_steps'])
        best, best_epoch = (ar['task_success_rate'], ar['exact_match'], -tf['loss']), 0
        best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        save_weights(output / 'epoch0.pt', best_weights, tokenizer, config, 0)
        (output / 'epoch0_metrics.json').write_text(json.dumps({'teacher_forced': tf, 'closed_loop': ar}, indent=2), encoding='utf-8')
        (output / 'epoch0_predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
        history.append({'epoch': 0, 'validation_loss': tf['loss'], 'validation_token_accuracy': tf['token_accuracy'],
                        'exact_match': best[1], 'task_success_rate': best[0], 'train_seconds': 0.,
                        'epoch_seconds': time.perf_counter() - begin, 'epoch_optimizer_steps': 0, 'optimizer_steps': 0})
        commit(0, False)
        save_weights(config['checkpoint'], best_weights, tokenizer, config, 0)
        print(f'epoch=0 TSR={best[0]:.4f} EM={best[1]:.4f} TF={tf["token_accuracy"]:.4f}', flush=True)

    optimizer_steps = 0
    for row in history:
        epoch_updates = row.setdefault("epoch_optimizer_steps", len(loader))
        optimizer_steps += epoch_updates
        if row.setdefault("optimizer_steps", optimizer_steps) != optimizer_steps:
            raise ValueError("Checkpoint contains inconsistent optimizer update counts")
    # On resume rebuild the CSV from the committed checkpoint before appending.
    temporary_history = history_path.with_suffix(".tmp")
    with temporary_history.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    temporary_history.replace(history_path)
    with history_path.open("a", newline="", encoding="utf-8") as f, (output / "training_log.txt").open("a", encoding="utf-8") as log:
        writer = csv.DictWriter(f, fieldnames=fields)
        for epoch in range(first_epoch, first_epoch if stop else epochs+1):
            begin = time.perf_counter()
            sampling = loader.dataset.select_epoch(epoch) if dynamic else None
            loss, accuracy, epoch_updates = train_epoch(model, loader, optimizer, config["gradient_clip"])
            optimizer_steps += epoch_updates
            train_seconds = time.perf_counter() - begin
            evaluate_now = epoch % interval == 0 or epoch == epochs
            tf = teacher_metrics(model, val_loader) if not dynamic or evaluate_now else None
            row = {"epoch": epoch, "train_loss": loss, "train_token_accuracy": accuracy,
                   "validation_loss": tf['loss'] if tf else '', "validation_token_accuracy": tf['token_accuracy'] if tf else '',
                   "exact_match": "", "task_success_rate": "", "train_seconds": train_seconds, "learning_rate": optimizer.param_groups[0]["lr"],
                   "epoch_optimizer_steps": epoch_updates, "optimizer_steps": optimizer_steps}
            if sampling is not None:
                row['sampling'] = json.dumps(sampling, sort_keys=True)
            stop = False
            improved = False
            if evaluate_now:
                ar, _ = evaluate_samples(model, tokenizer, validation, config["max_decode_steps"])
                row.update(exact_match=ar["exact_match"], task_success_rate=ar["task_success_rate"])
                key = (ar["task_success_rate"], ar["exact_match"], -tf["loss"])
                if best is None or key > best:
                    best, bad_checks, best_epoch = key, 0, epoch
                    if not overfit:
                        improved = True
                        best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
                else:
                    bad_checks += 1
                stop = (ar["exact_match"] >= config["overfit_target"] and ar["task_success_rate"] >= config["overfit_target"]) if overfit else (epoch >= config.get("min_epochs", 0) and bad_checks >= config["early_stopping_checks"])
            if scheduler is not None:
                scheduler.step(tf["loss"])
            row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
            row["epoch_seconds"] = time.perf_counter() - begin
            history.append(row)
            commit(epoch, stop)
            if improved:
                save_weights(config["checkpoint"], best_weights, tokenizer, config, best_epoch)
            writer.writerow(row)
            f.flush()
            message = (f"{name} epoch={epoch} loss={loss:.4f}" +
                       (f" val_loss={tf['loss']:.4f} TF={tf['token_accuracy']:.4f} EM={row['exact_match']} TSR={row['task_success_rate']}" if tf else '') +
                       f" seconds={row['epoch_seconds']:.2f}")
            print(message, flush=True)
            log.write(message + "\n")
            log.flush()
            if config.get("save_progress"):
                progress = {"experiment": name, "epoch": epoch, "best_epoch": best_epoch, "best": best, "bad_checks": bad_checks, "last": row, "completed": stop or epoch == epochs}
                temporary = output / "progress.tmp"
                temporary.write_text(json.dumps(progress, indent=2))
                temporary.replace(output / "progress.json")
            if stop:
                break
    result = {"epochs": history[-1]["epoch"], "wall_seconds": previous_seconds + time.perf_counter()-start,
              "resumed": resume,
              "train_seconds": sum(r["train_seconds"] for r in history),
              "optimizer_steps": optimizer_steps,
              "parameters": sum(p.numel() for p in model.parameters()), "initial_parameter_sha256": initial_hash,
              "best_epoch": best_epoch, "best_validation_task_success_rate": best[0],
              "best_validation_exact_match": best[1], "final": history[-1],
              "stop_reason": "overfit_target" if stop and overfit else "early_stopping" if stop else "epoch_limit"}
    temporary_summary = output / f"{name}_summary.tmp"
    temporary_summary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary_summary.replace(output / f"{name}_summary.json")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--experiment", choices=["overfit", "baseline", "all"], default="all")
    parser.add_argument("--resume", action="store_true", help="Restore model/optimizer/RNG for one experiment")
    args = parser.parse_args()
    if args.resume and args.experiment == "all":
        parser.error("Use --resume with a single experiment")
    config = yaml.safe_load(Path(args.config).read_text())
    if config["device"] != "cpu":
        raise ValueError("Stage 3 is CPU-only")
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(config["interop_threads"])
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    # Verify every frozen file first; held-out examples are not used in training.
    splits = load_splits(config["data_dir"], config.get("splits"), config.get("train_file"))
    tokenizer, vocabulary_check = experiment_tokenizer(splits['train'], config)
    (output / "vocabulary.json").write_text(json.dumps({"tokens": tokenizer.tokens,
                    "token_to_id": tokenizer.token_to_id, "action_tokens": ACTION_TOKENS}, indent=2))
    (output / "token_statistics.json").write_text(json.dumps({k: tokenizer.statistics(v) for k,v in splits.items()}, indent=2))
    if vocabulary_check is not None:
        (output / 'vocabulary_check.json').write_text(json.dumps(vocabulary_check, indent=2), encoding='utf-8')
    x = torch.tensor([2., 3.], requires_grad=True)
    x.square().sum().backward()
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    environment = {"python": sys.version, "interpreter": sys.executable, "torch": str(torch.__version__),
                   "numpy": np.__version__, "cpu": cpu, "logical_cpus": os.cpu_count(),
                   "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                   "cuda_build": torch.version.cuda, "cpu_backward_gradient": x.grad.tolist()}
    (output / "runtime.json").write_text(json.dumps(environment, indent=2))
    summary = {}
    if args.experiment in {"overfit", "all"}:
        chosen = random.Random(config["seed"]).sample(splits["train"], config["overfit_samples"])
        coverage = Counter(label for s in chosen for label in group_labels(s))
        for label in ("reasoning_attribute", "distance", "relative_spatial", "container_state_reasoning"):
            if not coverage[label]:
                raise ValueError(f"Overfit sample missing {label}")
        if not any(s["num_subtasks"] > 1 for s in chosen):
            raise ValueError("Overfit sample missing compound tasks")
        (output / "overfit_samples.json").write_text(json.dumps({"seed": config["seed"],
                    "sample_ids": [s["sample_id"] for s in chosen], "coverage": dict(coverage)}, indent=2))
        summary["overfit"] = run_experiment("overfit", chosen, chosen, tokenizer, config, output, args.resume)
    if args.experiment in {"baseline", "all"}:
        # Separate call reinitializes model AND optimizer; no overfit weights are reused.
        if args.experiment == "baseline" and (output / "overfit_summary.json").exists():
            summary["overfit"] = json.loads((output / "overfit_summary.json").read_text())
        summary["baseline"] = run_experiment("baseline", splits["train"], splits["validation"], tokenizer, config, output, args.resume)
    temporary_summary = output / "training_summary.tmp"
    temporary_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary_summary.replace(output / "training_summary.json")


if __name__ == "__main__":
    main()
