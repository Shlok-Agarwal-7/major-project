"""
Inference visualization for the pursuit-evasion system.

Runs episodes with frozen policies and produces a detailed animated GIF
showing pursuer-target assignments, agent labels, capture events, movement
trails, obstacles, ocean current, and a live stats panel.

Usage:
    python inference.py --checkpoint checkpoints/final_checkpoint.pt
    python inference.py --checkpoint checkpoints/final_checkpoint.pt --episodes 3 --save chase.gif
    python inference.py --checkpoint checkpoints/final_checkpoint.pt --save chase.gif --fps 15
"""

import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, FancyArrow
from matplotlib.lines import Line2D

from config import Config, stage_obstacle_radii
from environment import PursuitEvasionEnv, Obstacle
from auction import compute_assignment
from matd3_agent import MATD3Agent
from target_agent import TargetTD3Agent
from curriculum_manager import CurriculumManager


# distinct colors so each pursuer-target pairing is visually clear
PURSUER_COLORS = ["#2980b9", "#8e44ad", "#27ae60", "#e67e22", "#c0392b", "#16a085"]
TARGET_COLORS = ["#e74c3c", "#e84393", "#d35400", "#f39c12", "#fd79a8", "#e17055"]
ASSIGNMENT_COLORS = ["#2ecc71", "#9b59b6", "#1abc9c", "#f1c40f", "#3498db", "#e74c3c"]


def run_and_record(env, pursuer_agent, target_agent, cfg):
    """Run one episode, return list of frame dicts with all info needed to draw."""
    p_obs, t_obs = env.reset()
    frames = []
    done = False
    step = 0
    cumulative_p_reward = 0.0
    cumulative_t_reward = 0.0
    captures_so_far = 0

    while not done:
        step += 1
        assignment = compute_assignment(env.pursuer_pos, env.target_pos, env.active_targets)
        p_obs = [env._get_pursuer_obs(i, assignment) for i in range(env.num_pursuers)]

        p_actions = pursuer_agent.select_actions(p_obs, explore=False)
        t_actions = target_agent.select_actions(t_obs, explore=False)

        next_p_obs, next_t_obs, p_rew, t_rew, done, info = env.step(
            p_actions * cfg.env.max_speed_pursuer,
            t_actions * cfg.env.max_speed_target,
            assignment,
        )

        cumulative_p_reward += float(p_rew.sum())
        cumulative_t_reward += float(t_rew.sum())
        captures_so_far += len(info["captured_this_step"])

        frames.append({
            "step": step,
            "pursuer_pos": env.pursuer_pos.copy(),
            "target_pos": env.target_pos.copy(),
            "pursuer_vel": env.pursuer_vel.copy(),
            "target_vel": env.target_vel.copy(),
            "obstacle_centers": np.stack([ob.center for ob in env.obstacles], axis=0) if env.obstacles else np.zeros((0, 2), dtype=np.float32),
            "active_targets": env.active_targets.copy(),
            "assignment": dict(assignment),
            "captured_this_step": list(info["captured_this_step"]),
            "p_reward_step": float(p_rew.sum()),
            "t_reward_step": float(t_rew.sum()),
            "cumulative_p_reward": cumulative_p_reward,
            "cumulative_t_reward": cumulative_t_reward,
            "captures_so_far": captures_so_far,
            "done": done,
            "all_captured": info["all_captured"],
            "timeout": info["timeout"],
            "obstacle_abort": info.get("obstacle_abort", False),
        })

        p_obs = next_p_obs
        t_obs = next_t_obs

    return frames


def build_animation(all_episode_frames, env, cfg, fps=12):
    """
    Build a matplotlib animation from a list of episode frame-lists.
    Episodes are concatenated with a brief 'title card' gap between them.
    """
    ws = cfg.env.world_size
    n_p = env.num_pursuers
    n_t = env.num_targets

    # flatten episodes into one frame sequence with episode markers
    flat_frames = []
    ep_boundaries = []
    for ep_idx, ep_frames in enumerate(all_episode_frames):
        ep_boundaries.append(len(flat_frames))
        for f in ep_frames:
            f["episode"] = ep_idx + 1
            flat_frames.append(f)
        # add a few freeze frames at the end so the result is visible
        for _ in range(fps):
            end = dict(ep_frames[-1])
            end["_freeze"] = True
            flat_frames.append(end)

    total_frames = len(flat_frames)

    # --- figure layout: game area on left, stats panel on right ---
    fig = plt.figure(figsize=(12, 7.5))
    ax_game = fig.add_axes([0.05, 0.08, 0.58, 0.84])
    ax_stats = fig.add_axes([0.67, 0.08, 0.30, 0.84])
    ax_stats.axis("off")

    ax_game.set_xlim(-0.3, ws + 0.3)
    ax_game.set_ylim(-0.3, ws + 0.3)
    ax_game.set_aspect("equal")
    ax_game.set_xlabel("x")
    ax_game.set_ylabel("y")
    ax_game.set_facecolor("#f8f9fa")

    # world boundary
    ax_game.plot([0, ws, ws, 0, 0], [0, 0, ws, ws, 0], "k-", lw=2)

    # current field overlay (animated)
    grid_n = 24
    X0, Y0, U0, V0 = env.sample_current_field(grid_n, t_sim=0.0)
    S0 = np.sqrt(U0 * U0 + V0 * V0)
    vmax = max(float(S0.max()) * 1.2, 0.04)
    current_im = ax_game.imshow(
        S0,
        extent=[0, ws, 0, ws],
        origin="lower",
        cmap="Blues",
        alpha=0.28,
        vmin=0.0,
        vmax=vmax,
        zorder=0,
        aspect="equal",
    )
    q_stride = max(1, grid_n // 12)
    current_qv = ax_game.quiver(
        X0[::q_stride, ::q_stride],
        Y0[::q_stride, ::q_stride],
        U0[::q_stride, ::q_stride],
        V0[::q_stride, ::q_stride],
        color="#1e3799",
        alpha=0.55,
        width=0.004,
        angles="xy",
        scale_units="xy",
        scale=None,
        zorder=1,
    )

    # obstacles
    lethal_extra = float(getattr(env.cfg, "obstacle_lethal_extra", 0.0))
    obstacle_patches = []
    for ob in env.obstacles:
        kill_r = float(ob.radius) + float(env.cfg.agent_radius) + lethal_extra
        c = Circle(ob.center, kill_r, fc="#95a5a6", ec="#7f8c8d", lw=1.5, alpha=0.6, zorder=2)
        ax_game.add_patch(c)
        obstacle_patches.append(c)

    mode = str(cfg.env.ocean_current_model).lower()
    ax_game.text(
        ws * 0.02, ws * 0.96, f"water: {mode}",
        fontsize=8, color="#2d3436", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#bdc3c7", alpha=0.85),
        zorder=8,
    )

    # trail storage
    trail_len = 20
    p_trails_x = [[] for _ in range(n_p)]
    p_trails_y = [[] for _ in range(n_p)]
    t_trails_x = [[] for _ in range(n_t)]
    t_trails_y = [[] for _ in range(n_t)]

    # plot elements
    p_trail_lines = [ax_game.plot([], [], color=PURSUER_COLORS[i % len(PURSUER_COLORS)],
                                  alpha=0.25, lw=1.5, zorder=3)[0] for i in range(n_p)]
    t_trail_lines = [ax_game.plot([], [], color=TARGET_COLORS[j % len(TARGET_COLORS)],
                                  alpha=0.25, lw=1.5, zorder=3)[0] for j in range(n_t)]

    p_scatter = [ax_game.plot([], [], "o", color=PURSUER_COLORS[i % len(PURSUER_COLORS)],
                              markersize=12, markeredgecolor="white", markeredgewidth=1.2,
                              zorder=5)[0] for i in range(n_p)]
    t_scatter = [ax_game.plot([], [], "^", color=TARGET_COLORS[j % len(TARGET_COLORS)],
                              markersize=12, markeredgecolor="white", markeredgewidth=1.2,
                              zorder=5)[0] for j in range(n_t)]

    # captured X markers (one per target slot)
    cap_markers = [ax_game.plot([], [], "x", color="#2d3436", markersize=14, mew=3,
                                zorder=6)[0] for _ in range(n_t)]

    # assignment lines
    asgn_lines = [ax_game.plot([], [], "--", color=ASSIGNMENT_COLORS[i % len(ASSIGNMENT_COLORS)],
                               lw=1.8, alpha=0.5, zorder=4)[0] for i in range(n_p)]

    # agent labels
    p_labels = [ax_game.text(0, 0, f"P{i}", fontsize=7, fontweight="bold", ha="center",
                             va="bottom", color=PURSUER_COLORS[i % len(PURSUER_COLORS)],
                             zorder=7) for i in range(n_p)]
    t_labels = [ax_game.text(0, 0, f"T{j}", fontsize=7, fontweight="bold", ha="center",
                             va="bottom", color=TARGET_COLORS[j % len(TARGET_COLORS)],
                             zorder=7) for j in range(n_t)]

    # capture flash circles
    flash_circles = []

    # legend
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2980b9", markersize=8, label="Pursuers"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#e74c3c", markersize=8, label="Targets"),
        Line2D([0], [0], ls="--", color="#2ecc71", lw=1.5, label="Assignment"),
        Line2D([0], [0], marker="x", color="#2d3436", markersize=8, mew=2, ls="", label="Captured"),
    ]
    ax_game.legend(handles=legend_elements, loc="upper right", fontsize=7, framealpha=0.8)

    title_text = ax_game.set_title("", fontsize=11, fontweight="bold")

    # stats text objects
    stats_lines = ax_stats.text(0.0, 0.95, "", transform=ax_stats.transAxes, fontsize=10,
                                va="top", ha="left", family="monospace",
                                linespacing=1.8)

    prev_episode = [0]

    def update(frame_idx):
        f = flat_frames[frame_idx]
        ep = f["episode"]
        pp = f["pursuer_pos"]
        tp = f["target_pos"]
        ob_centers = f.get("obstacle_centers")
        active = f["active_targets"]
        asgn = f["assignment"]

        t_sim = float(f["step"]) * cfg.env.dt
        _, _, U, V = env.sample_current_field(grid_n, t_sim=t_sim)
        S = np.sqrt(U * U + V * V)
        current_im.set_data(S)
        current_qv.set_UVC(U[::q_stride, ::q_stride], V[::q_stride, ::q_stride])

        # clear trails on episode change
        if ep != prev_episode[0]:
            prev_episode[0] = ep
            for i in range(n_p):
                p_trails_x[i].clear()
                p_trails_y[i].clear()
            for j in range(n_t):
                t_trails_x[j].clear()
                t_trails_y[j].clear()
            for fc in flash_circles:
                fc.remove()
            flash_circles.clear()

        if ob_centers is not None:
            for oi, patch in enumerate(obstacle_patches):
                if oi < len(ob_centers):
                    patch.center = (float(ob_centers[oi, 0]), float(ob_centers[oi, 1]))

        # title
        status = ""
        if f.get("_freeze"):
            if f.get("obstacle_abort"):
                status = " -- OBSTACLE (HUNT ENDED)"
            elif f["all_captured"]:
                status = " -- ALL CAPTURED"
            elif f["timeout"]:
                status = " -- TIMEOUT"
        title_text.set_text(f"Episode {ep}  |  Step {f['step']}{status}")

        # pursuer positions, trails, labels
        for i in range(n_p):
            p_scatter[i].set_data([pp[i, 0]], [pp[i, 1]])
            p_labels[i].set_position((pp[i, 0], pp[i, 1] + 0.22))
            p_trails_x[i].append(pp[i, 0])
            p_trails_y[i].append(pp[i, 1])
            p_trail_lines[i].set_data(p_trails_x[i][-trail_len:], p_trails_y[i][-trail_len:])

        # target positions, trails, labels, capture markers
        for j in range(n_t):
            if active[j]:
                t_scatter[j].set_data([tp[j, 0]], [tp[j, 1]])
                t_scatter[j].set_alpha(1.0)
                t_labels[j].set_position((tp[j, 0], tp[j, 1] + 0.22))
                t_labels[j].set_alpha(1.0)
                cap_markers[j].set_data([], [])
            else:
                t_scatter[j].set_alpha(0.15)
                t_labels[j].set_alpha(0.3)
                cap_markers[j].set_data([tp[j, 0]], [tp[j, 1]])

            t_trails_x[j].append(tp[j, 0])
            t_trails_y[j].append(tp[j, 1])
            t_trail_lines[j].set_data(t_trails_x[j][-trail_len:], t_trails_y[j][-trail_len:])

        # flash circle on capture moment
        for cj in f.get("captured_this_step", []):
            flash = Circle(tp[cj], 0.35, fc="none", ec="#e74c3c", lw=2.5, alpha=0.7, ls="--", zorder=6)
            ax_game.add_patch(flash)
            flash_circles.append(flash)

        # assignment lines
        for i in range(n_p):
            if i in asgn and active[asgn[i]]:
                j = asgn[i]
                asgn_lines[i].set_data([pp[i, 0], tp[j, 0]], [pp[i, 1], tp[j, 1]])
                asgn_lines[i].set_alpha(0.5)
            else:
                asgn_lines[i].set_data([], [])

        # --- stats panel ---
        asgn_strs = []
        for i in sorted(asgn.keys()):
            j = asgn[i]
            st = "active" if active[j] else "captured"
            asgn_strs.append(f"  P{i} -> T{j}  ({st})")
        asgn_block = "\n".join(asgn_strs) if asgn_strs else "  (none)"

        active_count = int(active.sum())
        captured_count = n_t - active_count

        txt = (
            f"EPISODE  {ep}\n"
            f"Step     {f['step']}\n"
            f"\n"
            f"ASSIGNMENTS\n"
            f"{asgn_block}\n"
            f"\n"
            f"CAPTURES  {captured_count} / {n_t}\n"
            f"\n"
            f"REWARDS (cumulative)\n"
            f"  Pursuers  {f['cumulative_p_reward']:+.2f}\n"
            f"  Targets   {f['cumulative_t_reward']:+.2f}\n"
            f"\n"
            f"REWARD (this step)\n"
            f"  Pursuers  {f['p_reward_step']:+.3f}\n"
            f"  Targets   {f['t_reward_step']:+.3f}\n"
        )
        if f.get("_freeze"):
            if f.get("obstacle_abort"):
                txt += "\nRESULT: OBSTACLE CONTACT\n  Hunt ended"
            elif f["all_captured"]:
                txt += f"\nRESULT: ALL CAPTURED\n  in {f['step']} steps"
            else:
                txt += f"\nRESULT: TIMEOUT\n  {captured_count}/{n_t} captured"

        stats_lines.set_text(txt)

        return []

    anim = animation.FuncAnimation(fig, update, frames=total_frames, interval=1000 // fps, blit=False)
    return fig, anim


def main():
    parser = argparse.ArgumentParser(description="Inference visualization")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--save", type=str, default="inference.gif")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    config = Config()
    config.training.device = args.device

    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)

    curriculum = CurriculumManager.from_config(config.training)
    curriculum.load_state_dict(state["curriculum"])
    stage = curriculum.current_stage

    obstacles = [Obstacle(0.0, 0.0, r) for r in stage_obstacle_radii(stage)]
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

    print("=" * 55)
    print("  Inference Visualization")
    print(f"  Stage       : {curriculum.current_idx + 1}")
    print(f"  Pursuers    : {stage.num_pursuers}")
    print(f"  Targets     : {stage.num_targets}")
    print(f"  Obstacles   : {stage.num_obstacles}")
    print(f"  Current     : {stage.ocean_current}")
    print(f"  Episodes    : {args.episodes}")
    print("=" * 55)

    all_episode_frames = []
    for ep in range(1, args.episodes + 1):
        frames = run_and_record(env, pursuer_agent, target_agent, config)
        if frames[-1].get("obstacle_abort"):
            result = "OBSTACLE"
        else:
            result = "CAPTURED" if frames[-1]["all_captured"] else "TIMEOUT"
        caps = frames[-1]["captures_so_far"]
        steps = frames[-1]["step"]
        pr = frames[-1]["cumulative_p_reward"]
        print(f"  Ep {ep}: {result} | captures={caps}/{stage.num_targets} | "
              f"steps={steps} | p_reward={pr:+.2f}")
        all_episode_frames.append(frames)

    print(f"\nBuilding animation ({sum(len(e) for e in all_episode_frames)} frames)...")
    fig, anim = build_animation(all_episode_frames, env, config, fps=args.fps)

    if args.save.endswith(".gif"):
        anim.save(args.save, writer=animation.PillowWriter(fps=args.fps))
    else:
        anim.save(args.save, writer=animation.FFMpegWriter(fps=args.fps))

    plt.close(fig)
    print(f"Saved to {args.save}")


if __name__ == "__main__":
    main()
