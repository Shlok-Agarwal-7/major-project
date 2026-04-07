# Multi-Agent Pursuit-Evasion Reinforcement Learning System

A research-ready multi-agent reinforcement learning framework where **pursuer agents** learn to capture **adversarial target agents** in a continuous 2D environment using **MATD3** (Multi-Agent Twin Delayed Deep Deterministic Policy Gradient) with **auction-based coordination**, **curriculum learning**, **static obstacles**, and **environmental ocean currents**.

## Architecture

```
train.py ──> trainer.py ──> environment.py
                │            auction.py
                │            curriculum_manager.py
                ├──> matd3_agent.py ──> networks.py
                ├──> target_agent.py ──> networks.py
                └──> replay_buffer.py

evaluate.py ──> (loads checkpoint, runs frozen policies)
inference.py ──> (animated GIF of a single episode)
visualize_training.py ──> (plots training curves from log)
```

## Key Features

- **MATD3 for pursuers**: Shared actor network with twin centralized critics (CTDE paradigm)
- **Adversarial TD3 targets**: Targets are learning agents that maximize survival time
- **Auction-based assignment**: Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) assigns each pursuer to an optimal target every step
- **Curriculum learning**: Two-stage curriculum that progresses from open-field pursuit to obstacles + ocean current
- **Target warmup freeze**: Pursuers train against random targets for 300 episodes before targets start learning, preventing adversarial collapse
- **Delta-distance reward shaping**: Rewards closing the gap to assigned target rather than static proximity
- **Relative direction observation**: Pursuers receive a unit direction vector pointing toward their assigned target

## Setup

### Create virtual environment and install dependencies

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### Dependencies

| Package    | Version   |
|------------|-----------|
| PyTorch    | >= 2.0.0  |
| NumPy      | >= 1.24.0 |
| SciPy      | >= 1.10.0 |
| Matplotlib | >= 3.7.0  |

## Commands

### Training

```bash
# Train with default settings (50,000 episodes, CPU)
python train.py

# Set episode count
python train.py --episodes 5000

# Use GPU
python train.py --device cuda

# Set random seed
python train.py --seed 123

# Resume from a checkpoint
python train.py --resume checkpoints/checkpoint_ep1000.pt

# Combine options
python train.py --episodes 10000 --device cuda --seed 42
```

Training prints a live progress bar per episode showing capture rate, reward, and ETA. Checkpoints are saved periodically to `checkpoints/`.

### Evaluation

```bash
# Evaluate a trained checkpoint (5 episodes by default)
python evaluate.py --checkpoint checkpoints/final_checkpoint.pt

# Run more episodes
python evaluate.py --checkpoint checkpoints/final_checkpoint.pt --episodes 20

# Save the animation as a video
python evaluate.py --checkpoint checkpoints/final_checkpoint.pt --save output.mp4

# Save as GIF
python evaluate.py --checkpoint checkpoints/final_checkpoint.pt --save output.gif
```

Prints capture rate, average capture time, and collision rate.

### Inference (Animated Episode GIF)

```bash
# Generate a detailed animated GIF from a checkpoint
python inference.py --checkpoint checkpoints/final_checkpoint.pt

# Custom output path
python inference.py --checkpoint checkpoints/final_checkpoint.pt --output my_episode.gif
```

Produces a 2D animation showing pursuer-target assignments, movement trails, and captures.

### Visualize Training Curves

```bash
# Plot training metrics from the log file
python visualize_training.py
```

Reads `checkpoints/training_log.json` and plots pursuer reward, target reward, capture rate, and episode length over time. Marks curriculum stage transitions.

### Animate Training Results

```bash
# Save an animated GIF of the training curves
python animate_training_results.py

# Choose an output file
python animate_training_results.py --save training_results.gif

# Show the animation interactively when supported
python animate_training_results.py --show
```

The animation reads `checkpoints/training_log.json`, progressively reveals the training curves, and includes legends for capture rate, rewards, episode length, and curriculum stage.

### Brownian Motion Animation (Matplotlib)

```bash
# Default: 3D Brownian animation to MP4
python brownian_motion.py

# 2D animation with custom output
python brownian_motion.py --dims 2 --output Brownian2D.mp4

# Save as GIF (does not require ffmpeg)
python brownian_motion.py --output Brownian.gif --fps 18

# If ffmpeg is not on PATH, pass explicit location
python brownian_motion.py --ffmpeg-path C:\\FFmpeg\\bin\\ffmpeg.exe
```

## File Descriptions

| File | Description |
|------|-------------|
| `config.py` | Central configuration using Python dataclasses. All hyperparameters for the environment, MATD3, target TD3, and training/curriculum are defined here. |
| `environment.py` | Continuous 2D pursuit-evasion environment (Gymnasium-style). Handles agent dynamics, collision detection, capture logic, obstacle interaction, ocean current effects, observation construction, and reward computation. |
| `auction.py` | Auction-based target assignment using the Hungarian algorithm. Builds a distance cost matrix and returns an optimal pursuer-to-target mapping each step. |
| `networks.py` | PyTorch neural network architectures: `Actor` and `Critic` for MATD3 pursuers (centralized critics with joint input), and `TargetActor`/`TargetCritic` for single-agent target TD3. All use FC layers with ReLU activations. |
| `matd3_agent.py` | MATD3 agent for pursuers. Implements shared actor, twin centralized critics, target networks, delayed policy updates, target policy smoothing, and soft updates. Gradient clipping is applied to all optimizer steps. |
| `target_agent.py` | Single-agent TD3 for adversarial targets. Targets learn to maximize survival time with their own actor, twin critics, target networks, and replay buffer. |
| `replay_buffer.py` | Shared replay buffer for MATD3 storing per-agent transitions (obs, action, reward, next_obs, done). Separate buffer for the target agent. |
| `curriculum_manager.py` | Manages curriculum progression. Tracks a rolling capture rate and advances to the next stage when the threshold is exceeded. Preserves agent networks across stage transitions when agent counts remain constant. |
| `trainer.py` | Training orchestrator. Runs the episode loop, coordinates auction assignment, agent actions, environment stepping, buffer storage, and network updates. Implements target warmup freeze and simultaneous adversarial training. Saves checkpoints and training logs. |
| `train.py` | Entry point. Parses CLI arguments, sets random seeds, instantiates the `Trainer`, and runs training. |
| `evaluate.py` | Evaluation script. Loads a checkpoint, runs episodes with frozen policies and no noise, reports metrics, and optionally produces a Matplotlib animation (MP4/GIF). |
| `inference.py` | Generates a detailed animated GIF of a single episode showing pursuer-target assignments, agent trails, and capture events. |
| `visualize_training.py` | Reads `checkpoints/training_log.json` and plots training curves (reward, capture rate, episode length) with stage transition markers. |
| `requirements.txt` | Python package dependencies. |

## Configuration

All hyperparameters are centralized in `config.py`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `world_size` | 5.0 | Side length of the square world |
| `max_steps` | 200 | Maximum steps per episode |
| `max_speed_pursuer` | 1.5 | Pursuer max speed (2.5x faster than targets) |
| `max_speed_target` | 0.6 | Target max speed |
| `capture_radius` | 0.3 | Distance threshold for capture |
| `target_warmup_episodes` | 300 | Episodes before targets start training |
| `advancement_threshold` | 0.7 | Capture rate required to advance curriculum |
| `batch_size` (MATD3) | 512 | Batch size for pursuer training |
| `total_episodes` | 50,000 | Total training episodes |

## Curriculum Stages

| Stage | Pursuers | Targets | Obstacles | Ocean Current |
|-------|----------|---------|-----------|---------------|
| 1     | 3        | 3       | 0         | Off           |
| 2     | 3        | 3       | 3         | (0.05, 0.02)  |

Advancement from Stage 1 to Stage 2 occurs when the rolling capture rate (over the last 100 episodes) exceeds 70%. Agent networks and replay buffers are preserved across stage transitions.

## Reward Structure

**Pursuers:**
- +100 for capturing an assigned target
- -0.01 per timestep (encourages fast capture)
- -2.0 for colliding with an obstacle
- -0.1 for colliding with another agent
- Delta-distance shaping: `(old_dist - new_dist) * 3.0` per step (rewards closing the gap)

**Targets:**
- +0.01 per timestep survived
- -100 when captured

## Training Tips

- **Quick sanity check**: Run `python train.py --episodes 100` to verify rewards are trending in the right direction before committing to a long run.
- **GPU acceleration**: Use `--device cuda` if you have a CUDA-compatible GPU. The main bottleneck is the environment simulation (CPU-bound), but network updates benefit from GPU.
- **Watch for adversarial collapse**: If pursuers and targets both converge to corners, the target warmup freeze (first 300 episodes) should prevent this. Increase `target_warmup_episodes` if needed.
- **Checkpoints**: Training auto-saves every 1000 episodes. Use `--resume` to continue from any checkpoint.
