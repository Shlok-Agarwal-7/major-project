"""
Entry point for training the multi-agent pursuit-evasion system.

Usage:
    python train.py                        # train with defaults
    python train.py --episodes 10000       # override episode count
    python train.py --seed 123             # set random seed
    python train.py --device cuda          # use GPU
    python train.py --resume checkpoints/checkpoint_ep1000.pt
"""

import argparse
import random

import numpy as np
import torch

from config import Config
from trainer import Trainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train MATD3 pursuit-evasion")
    parser.add_argument("--episodes", type=int, default=None, help="Total training episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    config = Config()
    config.training.seed = args.seed

    # Select device. On this machine, only CPU is available: Intel HD Graphics
    # is not supported by PyTorch as a training backend, so we gracefully
    # fall back to CPU if CUDA is requested but unavailable.
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available on this system; falling back to CPU.")
        config.training.device = "cpu"
    else:
        config.training.device = args.device
    if args.episodes is not None:
        config.training.total_episodes = args.episodes

    set_seed(config.training.seed)

    trainer = Trainer(config)

    if args.resume:
        print(f"Resuming from {args.resume}")
        trainer.load_checkpoint(args.resume)

    print("=" * 60)
    print("Multi-Agent Pursuit-Evasion Training (MATD3)")
    print(f"  Device       : {config.training.device}")
    print(f"  Seed         : {config.training.seed}")
    print(f"  Episodes     : {config.training.total_episodes}")
    print(f"  Stages       : {len(config.training.curriculum_stages)}")
    print("=" * 60)

    trainer.train()
    trainer.save_checkpoint("final_checkpoint.pt")

    h = trainer.history
    print()
    print("=" * 60)
    print("Training Complete")
    print(f"  Final capture rate : {h.capture_rate[-1]:.2%}" if h.capture_rate else "  No episodes run")
    print(f"  Best capture rate  : {h.best_capture_rate:.2%} (episode {h.best_capture_rate_episode})")
    print(f"  Final stage        : {h.stage[-1]}" if h.stage else "")
    print(f"  Total episodes     : {len(h.episodes)}")
    print(f"  Wall time          : {h.wall_time[-1]:.1f}s" if h.wall_time else "")
    print("=" * 60)
    print(f"Checkpoint : checkpoints/final_checkpoint.pt")
    print(f"Log        : checkpoints/training_log.json")
    print("Run visualize_training.py to plot training curves.")


if __name__ == "__main__":
    main()
