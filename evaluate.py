"""
Evaluation and visualization for the trained pursuit-evasion system.

Usage:
    python evaluate.py --checkpoint checkpoints/final_checkpoint.pt
    python evaluate.py --checkpoint checkpoints/final_checkpoint.pt --episodes 10 --save video.mp4
"""

import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # non-interactive backend; switched to TkAgg when displaying live
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, FancyArrowPatch

from config import Config
from environment import PursuitEvasionEnv, Obstacle
from auction import compute_assignment
from matd3_agent import MATD3Agent
from target_agent import TargetTD3Agent
from curriculum_manager import CurriculumManager


# ------------------------------------------------------------------
# Run a single evaluation episode and record frames
# ------------------------------------------------------------------

def run_eval_episode(env, pursuer_agent, target_agent, max_speed_p, max_speed_t):
    """Run one episode with frozen policies and record per-step data."""
    p_obs, t_obs = env.reset()
    frames = []
    done = False
    total_p_reward = 0.0
    collisions = 0
    steps = 0

    while not done:
        steps += 1
        assignment = compute_assignment(env.pursuer_pos, env.target_pos, env.active_targets)
        p_obs = [env._get_pursuer_obs(i, assignment) for i in range(env.num_pursuers)]

        p_actions = pursuer_agent.select_actions(p_obs, explore=False)
        t_actions = target_agent.select_actions(t_obs, explore=False)

        p_actions_env = p_actions * max_speed_p
        t_actions_env = t_actions * max_speed_t

        next_p_obs, next_t_obs, p_rewards, t_rewards, done, info = env.step(
            p_actions_env, t_actions_env, assignment
        )

        total_p_reward += p_rewards.sum()
        if (p_rewards < -1.5).any():
            collisions += 1

        frames.append({
            "pursuer_pos": env.pursuer_pos.copy(),
            "target_pos": env.target_pos.copy(),
            "active_targets": env.active_targets.copy(),
            "assignment": dict(assignment),
        })

        p_obs = next_p_obs
        t_obs = next_t_obs

    return frames, info["all_captured"], steps, total_p_reward, collisions


# ------------------------------------------------------------------
# Matplotlib animation
# ------------------------------------------------------------------

def animate_episode(frames, env, save_path=None):
    """Create a 2D animation of one episode."""
    ws = env.cfg.world_size

    # try interactive backend when showing live
    if save_path is None:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-0.5, ws + 0.5)
    ax.set_ylim(-0.5, ws + 0.5)
    ax.set_aspect("equal")
    ax.set_title("Pursuit-Evasion Simulation")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # draw obstacles
    for ob in env.obstacles:
        circle = Circle(ob.center, ob.radius, color="gray", alpha=0.5)
        ax.add_patch(circle)

    # draw ocean current arrow (background)
    cur = env.ocean_current
    if np.linalg.norm(cur) > 1e-6:
        cx, cy = ws / 2, ws / 2
        scale = ws * 0.3 / (np.linalg.norm(cur) + 1e-8)
        ax.annotate(
            "", xy=(cx + cur[0] * scale, cy + cur[1] * scale), xytext=(cx, cy),
            arrowprops=dict(arrowstyle="->", color="deepskyblue", lw=2, alpha=0.4),
        )
        ax.text(cx, cy - 0.5, "current", ha="center", fontsize=8, color="deepskyblue", alpha=0.6)

    # draw world boundary
    ax.plot([0, ws, ws, 0, 0], [0, 0, ws, ws, 0], "k-", lw=1.5)

    n_p = frames[0]["pursuer_pos"].shape[0]
    n_t = frames[0]["target_pos"].shape[0]

    pursuer_dots, = ax.plot([], [], "bo", markersize=10, label="Pursuers")
    target_dots, = ax.plot([], [], "r^", markersize=10, label="Targets")
    captured_dots, = ax.plot([], [], "rx", markersize=12, mew=2)

    assignment_lines = [ax.plot([], [], "g--", lw=1, alpha=0.6)[0] for _ in range(n_p)]

    trail_length = 15
    pursuer_trails = [ax.plot([], [], "b-", alpha=0.2, lw=1)[0] for _ in range(n_p)]
    target_trails = [ax.plot([], [], "r-", alpha=0.2, lw=1)[0] for _ in range(n_t)]

    step_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10)
    ax.legend(loc="upper right")

    # store trail history
    p_trail_x = [[] for _ in range(n_p)]
    p_trail_y = [[] for _ in range(n_p)]
    t_trail_x = [[] for _ in range(n_t)]
    t_trail_y = [[] for _ in range(n_t)]

    def init():
        pursuer_dots.set_data([], [])
        target_dots.set_data([], [])
        captured_dots.set_data([], [])
        for line in assignment_lines:
            line.set_data([], [])
        for tr in pursuer_trails + target_trails:
            tr.set_data([], [])
        step_text.set_text("")
        return [pursuer_dots, target_dots, captured_dots, step_text] + assignment_lines + pursuer_trails + target_trails

    def update(frame_idx):
        f = frames[frame_idx]
        pp = f["pursuer_pos"]
        tp = f["target_pos"]
        active = f["active_targets"]
        asgn = f["assignment"]

        pursuer_dots.set_data(pp[:, 0], pp[:, 1])

        active_tp = tp[active]
        captured_tp = tp[~active]
        target_dots.set_data(active_tp[:, 0] if len(active_tp) > 0 else [], active_tp[:, 1] if len(active_tp) > 0 else [])
        captured_dots.set_data(captured_tp[:, 0] if len(captured_tp) > 0 else [], captured_tp[:, 1] if len(captured_tp) > 0 else [])

        for i in range(n_p):
            if i in asgn and active[asgn[i]]:
                j = asgn[i]
                assignment_lines[i].set_data([pp[i, 0], tp[j, 0]], [pp[i, 1], tp[j, 1]])
            else:
                assignment_lines[i].set_data([], [])

        # trails
        for i in range(n_p):
            p_trail_x[i].append(pp[i, 0])
            p_trail_y[i].append(pp[i, 1])
            pursuer_trails[i].set_data(p_trail_x[i][-trail_length:], p_trail_y[i][-trail_length:])
        for j in range(n_t):
            t_trail_x[j].append(tp[j, 0])
            t_trail_y[j].append(tp[j, 1])
            target_trails[j].set_data(t_trail_x[j][-trail_length:], t_trail_y[j][-trail_length:])

        active_count = int(active.sum())
        step_text.set_text(f"Step {frame_idx + 1}/{len(frames)}  |  Active targets: {active_count}")

        return [pursuer_dots, target_dots, captured_dots, step_text] + assignment_lines + pursuer_trails + target_trails

    anim = animation.FuncAnimation(
        fig, update, init_func=init, frames=len(frames), interval=80, blit=True,
    )

    if save_path:
        writer = animation.PillowWriter(fps=12) if save_path.endswith(".gif") else animation.FFMpegWriter(fps=12)
        anim.save(save_path, writer=writer)
        print(f"Animation saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate pursuit-evasion agents")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--save", type=str, default=None, help="Save animation path (.mp4 or .gif)")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    config = Config()
    config.training.device = args.device

    # load checkpoint to recover curriculum state
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)

    curriculum = CurriculumManager.from_config(config.training)
    curriculum.load_state_dict(state["curriculum"])
    stage = curriculum.current_stage

    obstacles = [Obstacle(cx, cy, r) for cx, cy, r in stage.obstacle_configs]
    env = PursuitEvasionEnv(
        num_pursuers=stage.num_pursuers,
        num_targets=stage.num_targets,
        obstacles=obstacles,
        ocean_current=stage.ocean_current,
        config=config.env,
    )

    pursuer_agent = MATD3Agent(
        obs_dim=env.pursuer_obs_dim,
        action_dim=env.action_dim,
        num_agents=stage.num_pursuers,
        config=config.matd3,
        device=args.device,
    )
    pursuer_agent.load_state_dict(state["pursuer_agent"])

    target_agent = TargetTD3Agent(
        obs_dim=env.target_obs_dim,
        action_dim=env.action_dim,
        config=config.target,
        device=args.device,
    )
    target_agent.load_state_dict(state["target_agent"])

    print("=" * 50)
    print("Evaluation")
    print(f"  Stage       : {curriculum.current_idx + 1}")
    print(f"  Pursuers    : {stage.num_pursuers}")
    print(f"  Targets     : {stage.num_targets}")
    print(f"  Obstacles   : {stage.num_obstacles}")
    print(f"  Current     : {stage.ocean_current}")
    print("=" * 50)

    capture_count = 0
    total_steps = 0
    total_collisions = 0
    all_frames = None

    for ep in range(1, args.episodes + 1):
        frames, captured, steps, reward, collisions = run_eval_episode(
            env, pursuer_agent, target_agent,
            config.env.max_speed_pursuer, config.env.max_speed_target,
        )
        capture_count += int(captured)
        total_steps += steps
        total_collisions += collisions

        print(f"  Episode {ep}: captured={captured}, steps={steps}, reward={reward:.2f}, collisions={collisions}")

        if all_frames is None:
            all_frames = frames

    print("-" * 50)
    print(f"Capture rate     : {capture_count / args.episodes:.2%}")
    print(f"Avg capture time : {total_steps / args.episodes:.1f} steps")
    print(f"Collision rate   : {total_collisions / args.episodes:.2f} per episode")

    # animate the first episode
    if all_frames:
        animate_episode(all_frames, env, save_path=args.save)


if __name__ == "__main__":
    main()
