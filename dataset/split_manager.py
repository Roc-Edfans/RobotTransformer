"""Predeclared OOD axes; the split is selected BEFORE generating a candidate."""
from pathlib import Path
import yaml


def load_config(path="configs/dataset.yaml"):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ranges = []
    for split, spec in config["splits"].items():
        end = spec["seed_start"] + spec["count"] * config["max_attempts_per_sample"]
        ranges.append((spec["seed_start"], end, split))
    for a, b in zip(sorted(ranges), sorted(ranges)[1:]):
        if a[1] > b[0]:
            raise ValueError("Environment seed ranges overlap")
    if set(config["train_template_families"]) & set(config["heldout_template_families"]):
        raise ValueError("Template families overlap")
    counts = config["counterfactual_pairs"]
    if set(counts) != {"position", "color", "occupancy", "language"} or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Invalid counterfactual quotas")
    if config["samples_per_scene"] != 2:
        raise ValueError("Each scene must have two samples")
    for split in config["counterfactual_splits"]:
        if 2*sum(counts.values()) > config["splits"][split]["count"]:
            raise ValueError("Counterfactual quota exceeds split size")
    if config["heldout_layout"] in config["train_layouts"]:
        raise ValueError("Layout distributions overlap")
    return config


def combinations(task):
    return {(s.operation, s.target.mode) for s in task.subtasks if s.target is not None}


def families_for(config, split):
    return config["heldout_template_families"] if split == "test_language" else config["train_template_families"]


def environment_parameters(config, split):
    parameters = dict(config["environment"])
    if split == "test_obstacle":
        parameters["obstacle_density"] = config["obstacle_test_density"]
    return parameters
