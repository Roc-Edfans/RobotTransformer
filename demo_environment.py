"""Execute transports and return; save one overview and one structured trace."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from environment import Action, GridEnvironment, execute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    from environment.visualizer import draw_environment, save_figure
    import matplotlib.pyplot as plt

    env = GridEnvironment.from_config(args.config, args.seed)
    initial = env.snapshot()
    pairs = list(zip((o.id for o in env.objects.values() if o.container_id is None),
                     (c.id for c in env.containers.values() if not c.full)))
    actions = []
    for oid, cid in pairs:
        actions.extend([Action("MOVE", oid), Action("GRASP", oid), Action("MOVE", cid), Action("RELEASE")])
    actions.extend([Action("RETURN"), Action("EOS")])
    panels = [(deepcopy(env), "Initial environment")]
    trace = []
    for index, action in enumerate(actions):
        result = execute(env, action)
        print(f"{index+1:02d} {str(action):28s} {result.reason}")
        trace.append({"action": asdict(action), "success": result.success, "reason": result.reason,
                      "path": result.path, "state": env.snapshot()})
        if not result.success:
            raise RuntimeError(f"Demo action failed: {action}: {result.reason}")
        if action.name == "GRASP" and len(panels) == 1:
            panels.append((deepcopy(env), "After first grasp"))
        if index == len(actions)-3:
            panels.append((deepcopy(env), "After final placement"))
    assert env.robot.position == env.robot.initial_position and env.robot.holding is None
    assert all(env.objects[o].container_id == c for o, c in pairs)
    panels.append((env, "Returned home: complete trajectory"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5*len(panels), 6), constrained_layout=True, squeeze=False)
    for ax, (state, title) in zip(axes.flat, panels):
        draw_environment(state, ax, title=title)
    save_figure(fig, args.output / "figures" / "execution")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "execution_trace.json").write_text(json.dumps({"initial_state": initial,
        "actions": trace, "task_success": True}, indent=2), encoding="utf-8")
    print(f"Verified {len(pairs)} deliveries and return; results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
