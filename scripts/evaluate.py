"""Evaluate a trained model or the scripted IK baseline on the panel task.

Examples:
  python -m scripts.evaluate --policy scripted --level 3 --episodes 140
  python -m scripts.evaluate --policy models/sac_level0_seed0/best_model.zip --level 0 --video

Prints the success rate per target switch, mean episode length of successful episodes, how often
the arm touched the panel body or disturbed another switch, and the peak motor torques per joint
(compared with the motor limits). With --video, saves one episode per
target switch to results/<name>_level<N>.mp4.
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np

from src.panel_env import LEVELS, PanelSwitchEnv
from src.scene import ARM_JOINTS, ARM_TORQUE_LIMIT
from src.scripted import ScriptedSwitchPolicy

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_policy(spec: str, env: PanelSwitchEnv):
    """Return act(obs) -> action for 'scripted' or a path to an SB3 .zip (SAC or PPO)."""
    if spec == "scripted":
        scripted = ScriptedSwitchPolicy(env)
        return scripted, lambda obs: scripted.act()
    from stable_baselines3 import PPO, SAC

    for algo in (SAC, PPO):
        try:
            model = algo.load(spec, device="cpu")
            return None, lambda obs: model.predict(obs, deterministic=True)[0]
        except (ValueError, KeyError, TypeError):
            continue
    raise ValueError(f"cannot load {spec} as SAC or PPO")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", default="scripted", help="'scripted' or path to a model .zip")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--video", action="store_true", help="save one episode per target as mp4")
    parser.add_argument("--camera", default="overview")
    args = parser.parse_args()

    env = PanelSwitchEnv(level=args.level, render_mode="rgb_array" if args.video else None,
                         camera=args.camera)
    scripted, act = load_policy(args.policy, env)
    targets = LEVELS[args.level].targets

    stats = defaultdict(lambda: defaultdict(list))
    all_peaks = []
    filmed = set()
    for ep in range(args.episodes):
        target = targets[ep % len(targets)]
        obs, info = env.reset(seed=args.seed + ep, options={"target": target})
        if scripted:
            scripted.reset()
        film = args.video and target not in filmed
        frames, touched, steps, done = [], False, 0, False
        peak = np.zeros(6)
        while not done:
            obs, _, terminated, truncated, info = env.step(act(obs))
            touched |= info["panel_contact"]
            peak = np.maximum(peak, np.abs(info["motor_torque"]))
            steps += 1
            done = terminated or truncated
            if film and steps % 2 == 0:
                frames.append(env.render())
        s = stats[target]
        s["success"].append(info["success"])
        s["panel_contact"].append(touched)
        all_peaks.append(peak)
        s["disturbed"].append(info["disturbed"] > 0)
        if info["success"]:
            s["steps"].append(steps)
        if film:
            filmed.add(target)
            name = "scripted" if args.policy == "scripted" else Path(args.policy).parent.name
            path = RESULTS_DIR / f"{name}_level{args.level}_{target.replace('_joint', '')}.mp4"
            imageio.mimsave(path, frames, fps=env.metadata["render_fps"] // 2)
            print(f"saved {path.name}")

    print(f"\npolicy={args.policy} level={args.level} episodes={args.episodes}")
    print(f"{'target':28s} {'success':>8s} {'steps':>6s} {'touch':>6s} {'disturb':>8s}")
    for target, s in stats.items():
        steps = f"{np.mean(s['steps']):.0f}" if s["steps"] else "-"
        print(f"{target:28s} {np.mean(s['success']):8.2f} {steps:>6s} "
              f"{np.mean(s['panel_contact']):6.2f} {np.mean(s['disturbed']):8.2f}")
    overall = np.mean([x for s in stats.values() for x in s["success"]])
    print(f"{'overall':28s} {overall:8.2f}")

    peaks = np.array(all_peaks)
    print(f"\n{'joint':34s} {'median peak':>11s} {'max peak':>9s} {'limit':>6s}  (N*m)")
    for i, name in enumerate(ARM_JOINTS):
        print(f"{name:34s} {np.median(peaks[:, i]):11.1f} {peaks[:, i].max():9.1f} {ARM_TORQUE_LIMIT[i]:6.0f}")


if __name__ == "__main__":
    main()
