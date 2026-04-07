"""
Animate training results stored in checkpoints/training_log.json.

The animation progressively reveals the training curves and includes a legend
for each metric so the output is easy to interpret.

Examples:
    python animate_training_results.py
    python animate_training_results.py --save training_results.gif
    python animate_training_results.py --save training_results.mp4 --fps 12
    python animate_training_results.py --log checkpoints/training_log.json --show
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def rolling_mean(values, window: int):
    arr = np.array(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    window = max(1, min(window, len(arr)))
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / window
    smoothed = np.convolve(arr, kernel, mode="same")
    half = window // 2
    for i in range(half):
        n = i + half + 1
        smoothed[i] = arr[:n].mean()
        smoothed[-(i + 1)] = arr[-n:].mean()
    return smoothed


def load_training_log(log_path: str):
    with open(log_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    episodes = np.array(data["episodes"], dtype=np.int32)
    capture_rate = np.array(data["capture_rate"], dtype=np.float64)
    captured = np.array(data["captured"], dtype=np.float64)
    pursuer_reward = np.array(data["pursuer_reward"], dtype=np.float64)
    target_reward = np.array(data["target_reward"], dtype=np.float64)
    steps = np.array(data["steps"], dtype=np.float64)
    stage = np.array(data["stage"], dtype=np.int32)
    stage_transitions = data.get("stage_transitions", [])

    return {
        "episodes": episodes,
        "capture_rate": capture_rate,
        "captured": captured,
        "pursuer_reward": pursuer_reward,
        "target_reward": target_reward,
        "steps": steps,
        "stage": stage,
        "stage_transitions": stage_transitions,
    }


def build_animation(log_data, window: int, fps: int, output_path: str | None, show: bool):
    episodes = log_data["episodes"]
    capture_rate = log_data["capture_rate"]
    captured = log_data["captured"]
    pursuer_reward = log_data["pursuer_reward"]
    target_reward = log_data["target_reward"]
    steps = log_data["steps"]
    stage = log_data["stage"]
    stage_transitions = log_data["stage_transitions"]

    total_episodes = len(episodes)
    window = max(1, min(window, max(1, total_episodes // 5)))

    cr_smooth = rolling_mean(capture_rate, window)
    pr_smooth = rolling_mean(pursuer_reward, window)
    tr_smooth = rolling_mean(target_reward, window)
    st_smooth = rolling_mean(steps, window)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    fig.suptitle("Training Results from checkpoints/training_log.json", fontsize=14, fontweight="bold")

    colors = {
        "capture": "#0984e3",
        "raw": "#c8d6e5",
        "target": "#d63031",
        "stage": "#fdcb6e",
        "transition": "#636e72",
        "threshold": "#e17055",
    }

    def add_stage_lines(ax):
        for ep in stage_transitions:
            ax.axvline(ep, color=colors["transition"], ls="--", lw=0.9, alpha=0.7)

    # Capture rate panel
    ax = axes[0, 0]
    ax.set_title("Capture Rate")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.05, 1.05)
    capture_raw_line, = ax.plot([], [], color=colors["raw"], lw=0.8, alpha=0.5, label="raw capture")
    capture_smooth_line, = ax.plot([], [], color=colors["capture"], lw=2.2, label=f"rolling mean (w={window})")
    threshold_line = ax.axhline(0.7, color=colors["threshold"], ls=":", lw=1.2, label="advancement threshold")
    add_stage_lines(ax)

    # Reward panel
    ax = axes[0, 1]
    ax.set_title("Rewards")
    ax.set_ylabel("Total Reward")
    pursuer_raw_line, = ax.plot([], [], color=colors["capture"], alpha=0.16, lw=0.6, label="pursuer raw")
    pursuer_smooth_line, = ax.plot([], [], color=colors["capture"], lw=2.0, label="pursuer smooth")
    target_raw_line, = ax.plot([], [], color=colors["target"], alpha=0.16, lw=0.6, label="target raw")
    target_smooth_line, = ax.plot([], [], color=colors["target"], lw=2.0, label="target smooth")
    reward_zero_line = ax.axhline(0, color="gray", ls="-", lw=0.6)
    add_stage_lines(ax)

    # Episode length panel
    ax = axes[1, 0]
    ax.set_title("Episode Length")
    ax.set_ylabel("Steps")
    ax.set_xlabel("Episode")
    steps_raw_line, = ax.plot([], [], color=colors["raw"], lw=0.7, alpha=0.7, label="raw steps")
    steps_smooth_line, = ax.plot([], [], color=colors["capture"], lw=2.0, label=f"rolling mean (w={window})")
    add_stage_lines(ax)

    # Curriculum stage panel
    ax = axes[1, 1]
    ax.set_title("Curriculum Stage")
    ax.set_ylabel("Stage")
    ax.set_xlabel("Episode")
    stage_line, = ax.step([], [], where="post", color=colors["stage"], lw=2.5, label="curriculum stage")
    add_stage_lines(ax)

    # Legends for all panels
    for ax in axes.flat:
        ax.grid(True, alpha=0.2)
        ax.legend(loc="best", fontsize=8)

    frame_count = total_episodes + 1

    def update(frame_idx):
        end = max(1, min(frame_idx, total_episodes))
        x = episodes[:end]

        capture_raw_line.set_data(x, captured[:end])
        capture_smooth_line.set_data(x, cr_smooth[:end])

        pursuer_raw_line.set_data(x, pursuer_reward[:end])
        pursuer_smooth_line.set_data(x, pr_smooth[:end])
        target_raw_line.set_data(x, target_reward[:end])
        target_smooth_line.set_data(x, tr_smooth[:end])

        steps_raw_line.set_data(x, steps[:end])
        steps_smooth_line.set_data(x, st_smooth[:end])

        stage_line.set_data(x, stage[:end])

        ax_capture = axes[0, 0]
        ax_rewards = axes[0, 1]
        ax_steps = axes[1, 0]
        ax_stage = axes[1, 1]

        for ax in (ax_capture, ax_rewards, ax_steps, ax_stage):
            ax.set_xlim(episodes[0], episodes[-1])

        ax_capture.set_ylim(-0.05, 1.05)

        reward_min = float(min(pursuer_reward[:end].min(), target_reward[:end].min()))
        reward_max = float(max(pursuer_reward[:end].max(), target_reward[:end].max()))
        reward_margin = max(10.0, 0.08 * (reward_max - reward_min if reward_max > reward_min else 1.0))
        ax_rewards.set_ylim(reward_min - reward_margin, reward_max + reward_margin)

        step_max = float(max(steps[:end].max(), 1.0))
        ax_steps.set_ylim(0, step_max + max(10.0, 0.1 * step_max))

        stage_max = max(2, int(stage[:end].max()))
        ax_stage.set_ylim(0.5, stage_max + 0.5)

        fig.suptitle(
            f"Training Results from checkpoints/training_log.json  |  Episode {x[-1]}/{episodes[-1]}",
            fontsize=14,
            fontweight="bold",
        )

        return [
            capture_raw_line,
            capture_smooth_line,
            pursuer_raw_line,
            pursuer_smooth_line,
            target_raw_line,
            target_smooth_line,
            steps_raw_line,
            steps_smooth_line,
            stage_line,
            threshold_line,
            reward_zero_line,
        ]

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=frame_count,
        interval=1000 // max(1, fps),
        blit=False,
        repeat=True,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".gif":
            writer = animation.PillowWriter(fps=fps)
        else:
            writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
        anim.save(str(output), writer=writer)
        print(f"Saved animation to: {output}")
    elif show:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            pass
        plt.show()
    else:
        fallback = Path("training_results.gif")
        writer = animation.PillowWriter(fps=fps)
        anim.save(str(fallback), writer=writer)
        print(f"Saved animation to: {fallback}")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Animate training results from checkpoints")
    parser.add_argument("--log", type=str, default="checkpoints/training_log.json", help="Path to training log")
    parser.add_argument("--save", type=str, default=None, help="Optional output path (.gif or .mp4)")
    parser.add_argument("--fps", type=int, default=12, help="Animation frames per second")
    parser.add_argument("--window", type=int, default=50, help="Rolling mean window size")
    parser.add_argument("--show", action="store_true", help="Display interactively instead of saving")
    args = parser.parse_args()

    if not Path(args.log).exists():
        print(f"Error: log file not found at {args.log}")
        print("Run training first so checkpoints/training_log.json exists.")
        sys.exit(1)

    log_data = load_training_log(args.log)
    build_animation(log_data, window=args.window, fps=args.fps, output_path=args.save, show=args.show)


if __name__ == "__main__":
    main()
