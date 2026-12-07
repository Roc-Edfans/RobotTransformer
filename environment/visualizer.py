"""Compact Matplotlib plotting, usable with the noninteractive Agg backend."""
from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "robottransformer-mpl"))
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

PALETTE = {"red": "#d1495b", "blue": "#277da8", "green": "#35966c",
           "yellow": "#e5b52e", "purple": "#9063b5"}
MARKERS = {"cube": "s", "sphere": "o", "cylinder": "h"}


def draw_environment(env, ax=None, show_path=True, title=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    ax.clear()
    ax.set(xlim=(-0.5, env.width-0.5), ylim=(-0.5, env.height-0.5),
           xlabel="x", ylabel="y", aspect="equal")
    ax.set_xticks(range(env.width))
    ax.set_yticks(range(env.height))
    ax.set_xticks(np.arange(-0.5, env.width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.height, 1), minor=True)
    ax.grid(which="minor", color="#dfe3e8", linewidth=0.6)
    ax.tick_params(which="both", length=0, labelsize=8)
    for x, y in sorted(env.obstacles):
        ax.add_patch(Rectangle((x-0.48, y-0.48), 0.96, 0.96, facecolor="#56616e"))
    for c in env.containers.values():
        x, y = c.position
        ax.add_patch(Rectangle((x-0.38, y-0.38), 0.76, 0.76, linewidth=2,
                              edgecolor=PALETTE[c.color], facecolor="#f2f4f7"))
        ax.text(x, y-0.26, f"{c.id.replace('container_', 'B')} [{len(c.object_ids)}/{c.capacity}]",
                ha="center", va="top", fontsize=6, zorder=8,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.3))
    if show_path and len(env.trajectory) > 1:
        xy = np.array(env.trajectory)
        ax.plot(xy[:, 0], xy[:, 1], color="#2c718e", linewidth=1.8, alpha=0.65, zorder=2)
    ax.scatter(*env.robot.initial_position, marker="o", s=420, facecolors="none",
               edgecolors="#172b4d", linewidth=1.2, zorder=5)
    for o in env.objects.values():
        if not o.is_grasped:
            x, y = o.position
            if o.container_id:
                members = env.containers[o.container_id].object_ids
                x += (members.index(o.id)-(len(members)-1)/2)*0.25
                y += 0.1
            ax.scatter(x, y, marker=MARKERS[o.shape], s=120, color=PALETTE[o.color],
                       edgecolor="#30343b", linewidth=0.6, zorder=4)
            ax.text(x, y+0.21, o.id.replace("object_", "O"), fontsize=6, ha="center", zorder=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.3))
    ax.scatter(*env.robot.position, marker="P", s=150, color="#172b4d", edgecolor="white", zorder=6)
    if env.robot.holding:
        o = env.objects[env.robot.holding]
        ax.scatter(o.position[0]+0.22, o.position[1]+0.22, marker=MARKERS[o.shape],
                   s=65, color=PALETTE[o.color], edgecolor="#30343b", zorder=7)
    ax.set_title(f"{title or env.current_action}\nHolding: {env.robot.holding or 'none'}", fontsize=11)
    handles = [Line2D([], [], marker="P", linestyle="", color="#172b4d", markersize=9,
                      markeredgecolor="white", label="Robot"),
               *[Line2D([], [], marker=m, linestyle="", color="#56616e", markersize=5, label=label)
                 for m, label in [("s", "Cube"), ("o", "Sphere"), ("h", "Cylinder")]]]
    handles += [Line2D([], [], marker="o", markerfacecolor="none", color="#172b4d", linestyle="", markersize=10, label="Start"),
                Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#56616e", label="Box"),
                Rectangle((0, 0), 1, 1, facecolor="#56616e", label="Obstacle")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4,
              frameon=False, fontsize=8)
    return ax


def save_figure(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=170, bbox_inches="tight")
    plt.close(fig)
