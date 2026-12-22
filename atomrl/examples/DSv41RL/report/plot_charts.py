"""Draw the DSv41RL report charts from report/data/*.csv into report/charts/.

Usage: python3 report/plot_charts.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CHARTS = HERE / "charts"

AMD = "#ED1C24"
GREY = "#888888"


def rows(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def num(value):
    return float(value) if value not in ("", None) else None


def step_time_chart():
    data = rows("step_time.csv")
    fig, (ax_lora, ax_full) = plt.subplots(1, 2, figsize=(12, 4.8))

    lora = [
        ("MI355X\nL1", "L1 (with routed-expert LoRA)", "MI355X"),
        (
            "MI355X\ngradient rows only",
            "train only rows with gradient (with routed-expert LoRA)",
            "MI355X",
        ),
    ]
    phases = [
        ("gen_s", "generation"),
        ("old_logprob_s", "old-policy log-prob"),
        ("update_s", "training update"),
        ("sync_s", "weight sync"),
    ]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    for i, (label, row_name, side) in enumerate(lora):
        row = next(
            r for r in data if r["row"] == row_name and r["side"] == side and r["gen_s"]
        )
        bottom = 0.0
        for (key, phase), color in zip(phases, colors):
            value = num(row[key])
            ax_lora.bar(
                i, value, bottom=bottom, color=color, label=phase if i == 0 else None
            )
            bottom += value
        ax_lora.text(i, bottom + 4, f"{num(row['step_s']):.1f} s", ha="center")
    ax_lora.set_xticks(range(len(lora)), [x[0] for x in lora])
    ax_lora.set_ylabel("seconds per step")
    ax_lora.set_title("LoRA: DeepSeek-V4.1-Flash, 8 GPUs")
    ax_lora.legend(fontsize=8, loc="upper right")

    full = [
        ("MI355X\n16 GPUs", "full-parameter GRPO", "MI355X"),
        (
            "MI355X, optimizer\non NVMe",
            "optimizer state fully on NVMe; generation without CUDA graph",
            "MI355X",
        ),
    ]
    segments = [
        ("gen_plus_sync_s", "generation + weight sync"),
        ("logprob_plus_train_s", "log-prob + training"),
    ]
    seg_colors = ["#4C72B0", "#C44E52"]
    for i, (label, row_name, side) in enumerate(full):
        row = next(r for r in data if r["row"] == row_name and r["side"] == side)
        bottom = 0.0
        for (key, segment), color in zip(segments, seg_colors):
            value = num(row[key])
            ax_full.bar(
                i, value, bottom=bottom, color=color, label=segment if i == 0 else None
            )
            bottom += value
        ax_full.text(i, bottom + 8, f"{num(row['step_s']):.0f} s", ha="center")
    ax_full.set_xticks(range(len(full)), [x[0] for x in full])
    ax_full.set_title("Full-parameter: DeepSeek-V4.1-Flash, 16 GPUs")
    ax_full.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(CHARTS / "fig1_step_time.png", dpi=150)
    plt.close(fig)


def lora_validation_chart():
    data = rows("lora_validation.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {
        "lora-v8403-native-t073e-087": {
            "color": GREY,
            "marker": "s",
            "linestyle": "--",
        },
        "l1-median3": {"color": AMD, "marker": "D", "linestyle": "-"},
        "l2-median3": {"color": "#F28E2B", "marker": "^", "linestyle": ":"},
    }
    for run, style in styles.items():
        points = [r for r in data if r["run"] == run]
        steps = [int(r["step"]) for r in points]
        accs = [100 * float(r["val_acc"]) for r in points]
        ax.plot(steps, accs, label=points[0]["label"], **style)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("LoRA validation accuracy, 128 prompts x 8 samples")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS / "fig2_lora_validation.png", dpi=150)
    plt.close(fig)


def full_convergence_chart():
    data = rows("full_convergence.csv")
    fig, (ax_eval, ax_reward) = plt.subplots(1, 2, figsize=(12, 4.5))

    for run, color, marker in (
        ("f-fp80-plain", AMD, "o"),
        ("f-fp80-zeroadv2", "#F28E2B", "^"),
    ):
        points = [r for r in data if r["run"] == run and r["metric"] == "val_acc"]
        ax_eval.plot(
            [int(r["step_or_window"]) for r in points],
            [float(r["value"]) for r in points],
            color=color,
            marker=marker,
            label=points[0]["label"],
        )
    ax_eval.set_xlabel("training step")
    ax_eval.set_ylabel("validation accuracy")
    ax_eval.set_title("Full-parameter validation accuracy, 256 prompts x 4 samples")
    ax_eval.legend(fontsize=8)

    reward = [
        r
        for r in data
        if r["run"] == "f-fp80-plain" and r["metric"] == "train_reward_5step_mean"
    ]
    centers = [int(r["step_or_window"].split("-")[0]) + 2 for r in reward]
    ax_reward.plot(
        centers,
        [float(r["value"]) for r in reward],
        color=AMD,
        marker="o",
        label=reward[0]["label"],
    )
    ax_reward.set_xlabel("training step")
    ax_reward.set_ylabel("training reward (5-step mean)")
    ax_reward.set_title("Full-parameter training reward")
    ax_reward.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(CHARTS / "fig3_full_convergence.png", dpi=150)
    plt.close(fig)


def single_factor_chart():
    data = rows("full_single_factor.csv")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels = [r["change_as_in_miles"] for r in data]
    deltas = [float(r["delta_s"]) for r in data]
    ax.barh(range(len(data)), deltas, color=[AMD, AMD, GREY])
    for i, value in enumerate(deltas):
        ax.text(value + 2, i, f"+{value:.0f} s", va="center")
    ax.set_yticks(range(len(data)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("extra seconds per step on MI355X")
    ax.set_title("Full-parameter: cost of each Miles system choice on MI355X")
    fig.tight_layout()
    fig.savefig(CHARTS / "fig4_full_single_factor.png", dpi=150)
    plt.close(fig)


def main():
    CHARTS.mkdir(exist_ok=True)
    step_time_chart()
    lora_validation_chart()
    full_convergence_chart()
    single_factor_chart()


if __name__ == "__main__":
    main()
