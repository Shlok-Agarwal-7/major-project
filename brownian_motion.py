"""
Generate animated 2D or 3D Brownian motion paths with Matplotlib.

Examples:
    python brownian_motion.py
    python brownian_motion.py --dims 2 --output Brownian2D.mp4
    python brownian_motion.py --dims 3 --num-paths 12 --steps 700 --seed 7
    python brownian_motion.py --output Brownian.gif --fps 18
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # needed for 3D projection registration


def generate_random_path(dt: float, steps: int, dims: int) -> np.ndarray:
    """Return one Brownian path with shape [dims, steps]."""
    increments = np.sqrt(dt) * np.random.randn(dims, steps)
    return np.cumsum(increments, axis=1)


def update_lines(frame_idx: int, data_paths, lines, dims: int):
    """Animation callback that updates line traces up to frame_idx."""
    for line, path in zip(lines, data_paths):
        line.set_data(path[0:2, :frame_idx])
        if dims == 3:
            line.set_3d_properties(path[2, :frame_idx])
    return lines


def symmetric_limits(data_paths) -> tuple[float, float]:
    """Compute symmetric plot limits across all dimensions and paths."""
    max_abs = 0.0
    for p in data_paths:
        max_abs = max(max_abs, float(np.max(np.abs(p))))
    bound = max(1.0, max_abs * 1.1)
    return -bound, bound


def build_animation(args):
    np.random.seed(args.seed)

    dt = args.total_time / (args.steps - 1)
    data = [generate_random_path(dt, args.steps, args.dims) for _ in range(args.num_paths)]
    lo, hi = symmetric_limits(data)

    if args.dims == 2:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("X(t)")
        ax.set_ylabel("Y(t)")
        ax.set_title("2D Discretized Brownian Paths")
        ax.grid(True, alpha=0.25)
        lines = [ax.plot(path[0, 0:1], path[1, 0:1], lw=1.4)[0] for path in data]
    else:
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_xlim3d([lo, hi])
        ax.set_ylim3d([lo, hi])
        ax.set_zlim3d([lo, hi])
        ax.set_xlabel("X(t)")
        ax.set_ylabel("Y(t)")
        ax.set_zlabel("Z(t)")
        ax.set_title("3D Discretized Brownian Paths")
        lines = [ax.plot(path[0, 0:1], path[1, 0:1], path[2, 0:1], lw=1.2)[0] for path in data]

    anim = animation.FuncAnimation(
        fig,
        update_lines,
        frames=args.steps + 1,
        fargs=(data, lines, args.dims),
        interval=args.interval_ms,
        repeat=True,
        blit=False,
    )

    output = Path(args.output)
    suffix = output.suffix.lower()

    if suffix == ".gif":
        writer = animation.PillowWriter(fps=args.fps)
    else:
        if args.ffmpeg_path:
            plt.rcParams["animation.ffmpeg_path"] = args.ffmpeg_path
        writer = animation.FFMpegWriter(fps=args.fps, bitrate=args.bitrate)

    output.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(output), writer=writer)
    plt.close(fig)
    print(f"Saved Brownian animation to: {output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Brownian motion animation using Matplotlib")
    parser.add_argument("--dims", type=int, choices=[2, 3], default=3, help="Animation dimensionality")
    parser.add_argument("--steps", type=int, default=501, help="Number of discretization points")
    parser.add_argument("--total-time", type=float, default=1.0, help="Total simulation time")
    parser.add_argument("--num-paths", type=int, default=10, help="Number of Brownian paths")
    parser.add_argument("--fps", type=int, default=15, help="Output frames per second")
    parser.add_argument("--interval-ms", type=int, default=30, help="Animation interval in milliseconds")
    parser.add_argument("--bitrate", type=int, default=1800, help="Bitrate for MP4 output")
    parser.add_argument("--seed", type=int, default=5, help="Random seed")
    parser.add_argument(
        "--output",
        type=str,
        default="Brownianmotion3D.mp4",
        help="Output path (.mp4 for ffmpeg, .gif for Pillow)",
    )
    parser.add_argument(
        "--ffmpeg-path",
        type=str,
        default=None,
        help="Optional explicit ffmpeg executable path (for MP4 export)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    build_animation(parse_args())
