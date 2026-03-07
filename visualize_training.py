"""
Visualize training metrics from a training_log.json produced by trainer.py.

Generates a multi-panel figure with:
  1. Capture rate over episodes (rolling window + raw)
  2. Pursuer & target rewards
  3. Episode length (steps)
  4. Curriculum stage progression

Vertical dashed lines mark curriculum stage transitions.
A summary table with key numbers is printed to the console.

Usage:
    python visualize_training.py
    python visualize_training.py --log checkpoints/training_log.json --save training_curves.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def rolling_mean(values, window: int):
    """Compute a centred rolling mean, padding edges with NaN."""
    arr = np.array(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    smoothed = np.convolve(arr, kernel, mode="same")
    # edge correction: first and last half-windows are partial
    half = window // 2
    for i in range(half):
        n = i + half + 1
        smoothed[i] = arr[:n].mean()
        smoothed[-(i + 1)] = arr[-n:].mean()
    return smoothed


# ------------------------------------------------------------------
# Main plotting
# ------------------------------------------------------------------

def plot_training(log_path: str, save_path: str = None, window: int = 50):
    with open(log_path, "r") as f:
        data = json.load(f)

    episodes = np.array(data["episodes"])
    capture_rate = np.array(data["capture_rate"])
    captured = np.array(data["captured"], dtype=np.float64)
    p_reward = np.array(data["pursuer_reward"])
    t_reward = np.array(data["target_reward"])
    steps = np.array(data["steps"])
    stage = np.array(data["stage"])
    stage_transitions = data.get("stage_transitions", [])
    wall_time = np.array(data.get("wall_time", []))

    n_episodes = len(episodes)
    window = min(window, max(n_episodes // 5, 1))

    cr_smooth = rolling_mean(capture_rate, window)
    pr_smooth = rolling_mean(p_reward, window)
    tr_smooth = rolling_mean(t_reward, window)
    st_smooth = rolling_mean(steps, window)

    # --- Print summary -----------------------------------------------------------
    best_cr = capture_rate.max()
    best_cr_ep = int(episodes[np.argmax(capture_rate)])
    final_cr = capture_rate[-1] if len(capture_rate) else 0.0
    final_stage = int(stage[-1]) if len(stage) else 1

    print("=" * 62)
    print("  TRAINING SUMMARY")
    print("=" * 62)
    print(f"  Total episodes       : {n_episodes}")
    print(f"  Final stage reached  : {final_stage}")
    print(f"  Stage transitions at : {stage_transitions if stage_transitions else 'none'}")
    print()
    print(f"  Best capture rate    : {best_cr:.2%}   (episode {best_cr_ep})")
    print(f"  Final capture rate   : {final_cr:.2%}")
    print()
    print(f"  Avg pursuer reward   : {p_reward.mean():.2f}")
    print(f"  Avg target reward    : {t_reward.mean():.2f}")
    print(f"  Avg episode length   : {steps.mean():.1f} steps")
    if len(wall_time):
        print(f"  Total wall time      : {wall_time[-1]:.1f}s")
    print("=" * 62)

    # --- Figure ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    fig.suptitle("Multi-Agent Pursuit-Evasion  --  Training Curves", fontsize=14, fontweight="bold")

    colors = {
        "raw": "#c8d6e5",
        "smooth": "#0984e3",
        "target": "#d63031",
        "stage": "#fdcb6e",
        "trans": "#636e72",
    }

    def add_stage_lines(ax):
        for ep in stage_transitions:
            ax.axvline(ep, color=colors["trans"], ls="--", lw=0.9, alpha=0.7)

    # 1. Capture Rate
    ax = axes[0, 0]
    ax.fill_between(episodes, 0, captured, alpha=0.10, color=colors["smooth"], label="raw (binary)")
    ax.plot(episodes, cr_smooth, color=colors["smooth"], lw=2, label=f"rolling mean (w={window})")
    ax.axhline(0.7, color="#e17055", ls=":", lw=1, alpha=0.6, label="advancement threshold")
    ax.set_ylabel("Capture Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Capture Rate")
    # annotate best
    ax.annotate(
        f"best {best_cr:.1%} @ ep {best_cr_ep}",
        xy=(best_cr_ep, best_cr), xytext=(best_cr_ep, best_cr + 0.08),
        fontsize=8, color=colors["smooth"], ha="center",
        arrowprops=dict(arrowstyle="->", color=colors["smooth"], lw=0.8),
    )
    add_stage_lines(ax)

    # 2. Rewards
    ax = axes[0, 1]
    ax.plot(episodes, pr_smooth, color=colors["smooth"], lw=2, label="pursuer (smooth)")
    ax.plot(episodes, tr_smooth, color=colors["target"], lw=2, label="target (smooth)")
    ax.plot(episodes, p_reward, color=colors["smooth"], alpha=0.15, lw=0.5)
    ax.plot(episodes, t_reward, color=colors["target"], alpha=0.15, lw=0.5)
    ax.axhline(0, color="gray", ls="-", lw=0.5)
    ax.set_ylabel("Total Reward")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Pursuer & Target Rewards")
    add_stage_lines(ax)

    # 3. Episode Length
    ax = axes[1, 0]
    ax.plot(episodes, steps, color=colors["raw"], lw=0.5)
    ax.plot(episodes, st_smooth, color=colors["smooth"], lw=2, label=f"smooth (w={window})")
    ax.set_ylabel("Steps")
    ax.set_xlabel("Episode")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Episode Length")
    add_stage_lines(ax)

    # 4. Curriculum Stage
    ax = axes[1, 1]
    ax.step(episodes, stage, where="post", color=colors["stage"], lw=2.5)
    ax.set_ylabel("Stage")
    ax.set_xlabel("Episode")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(0.5, max(stage) + 0.5)
    ax.set_title("Curriculum Stage")
    for ep in stage_transitions:
        s = stage[np.searchsorted(episodes, ep)]
        ax.annotate(f"stage {s}", xy=(ep, s), fontsize=8, color=colors["trans"],
                    xytext=(ep + n_episodes * 0.02, s + 0.15))
    add_stage_lines(ax)

    for row in axes:
        for a in row:
            a.grid(True, alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved to {save_path}")
    else:
        # try showing interactively
        try:
            matplotlib.use("TkAgg")
            plt.show()
        except Exception:
            fallback = "training_curves.png"
            fig.savefig(fallback, dpi=150, bbox_inches="tight")
            print(f"\nCould not open interactive window. Saved to {fallback}")

    plt.close(fig)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualize training metrics")
    parser.add_argument("--log", type=str, default="checkpoints/training_log.json",
                        help="Path to training_log.json")
    parser.add_argument("--save", type=str, default="training_curves.png",
                        help="Save plot to this path (png/pdf/svg)")
    parser.add_argument("--window", type=int, default=50,
                        help="Rolling mean window size")
    args = parser.parse_args()

    if not Path(args.log).exists():
        print(f"Error: log file not found at {args.log}")
        print("Run training first:  python train.py --episodes 500")
        sys.exit(1)

    plot_training(args.log, save_path=args.save, window=args.window)


if __name__ == "__main__":
    main()
