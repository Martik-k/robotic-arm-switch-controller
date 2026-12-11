"""Evaluate a trained model or the scripted IK baseline on the panel task.

Examples:
  python -m scripts.evaluate_panel --policy scripted --kind all --stage 2 --episodes 240
  python -m scripts.evaluate_panel --policy models/sac_cartesian_toggle_s2/best_model.zip --kind toggle --stage 2 --video

Prints the success rate per target switch, mean episode length of successful episodes, how often
the arm touched the panel body or disturbed another switch, and the peak motor torques per joint
(compared with the motor limits). With --video, saves episodes of the first --max-videos target
switches to results/<name>_<kind>_s<stage>_<switch>.mp4. A model's action mode is read from its
action size.
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np

from src.panel_env import KIND_TARGETS, STAGES, PanelSwitchEnv, make_task
from src.scene import ARM_JOINTS, ARM_TORQUE_LIMIT
from src.scripted import ScriptedSwitchPolicy

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_model(path: str):
    from stable_baselines3 import PPO, SAC

    for algo in (SAC, PPO):
        try:
            return algo.load(path, device="cpu")
        except (ValueError, KeyError, TypeError):
            continue
    raise ValueError(f"cannot load {path} as SAC or PPO")


def make_env_and_policy(spec: str, **env_kwargs):
    """Return (env, scripted controller or None, act(obs) -> action) for 'scripted' or a model .zip."""
    if spec == "scripted":
        env = PanelSwitchEnv(action_mode="joint", **env_kwargs)
        scripted = ScriptedSwitchPolicy(env)
        return env, scripted, lambda obs: scripted.act()
    model = load_model(spec)
    mode = "cartesian" if model.action_space.shape[0] == 4 else "joint"
    env = PanelSwitchEnv(action_mode=mode, **env_kwargs)
    return env, None, lambda obs: model.predict(obs, deterministic=True)[0]


def evaluate(policy: str, kind: str, stage: int, episodes: int, seed: int = 12345,
             video: bool = False, max_videos: int = 3, camera: str = "overview") -> dict:
    """Run the episodes and return per-target stats, overall success and peak torques."""
    env, scripted, act = make_env_and_policy(policy, kind=kind, stage=stage, camera=camera,
                                             render_mode="rgb_array" if video else None)
    targets = make_task(kind, stage).targets
    stats = defaultdict(lambda: defaultdict(list))
    peaks, filmed = [], []
    name = "scripted" if policy == "scripted" else Path(policy).parent.name
    for ep in range(episodes):
        target = targets[ep % len(targets)]
        obs, info = env.reset(seed=seed + ep, options={"target": target})
        if scripted:
            scripted.reset()
        film = video and target not in filmed and len(filmed) < max_videos
        frames, touched, steps, done = [], False, 0, False
        peak = np.zeros(6)
        prev_action, change, success_step = None, [], None
        tcp = [env.tcp_pos()]
        while not done:
            action = np.asarray(act(obs), dtype=np.float64)
            if prev_action is not None:
                change.append(float(np.abs(action - prev_action).mean()))
            prev_action = action
            obs, _, terminated, truncated, info = env.step(action)
            tcp.append(env.tcp_pos())
            touched |= info["panel_contact"]
            peak = np.maximum(peak, np.abs(info["motor_torque"]))
            steps += 1
            done = terminated or truncated
            if info["success"] and success_step is None:
                success_step = steps
            if film:
                frames.append(env.render())
        s = stats[target]
        s["success"].append(float(success_step is not None))
        s["panel_contact"].append(touched)
        s["disturbed"].append(info["disturbed"] > 0)
        s["action_change"].append(float(np.mean(change)) if change else 0.0)
        vel = np.diff(np.array(tcp), axis=0) / env.control_dt
        s["tcp_speed_p95"].append(float(np.percentile(np.linalg.norm(vel, axis=1), 95)))
        # mean |change of TCP velocity| per step, m/s: lower = smoother path
        s["tcp_accel"].append(float(np.linalg.norm(np.diff(vel, axis=0), axis=1).mean()) if len(vel) > 1 else 0.0)
        if success_step is not None:
            s["steps"].append(success_step)
        peaks.append(peak)
        if film:
            filmed.append(target)
            path = RESULTS_DIR / f"{name}_{kind}_s{stage}_{target.replace('_joint', '')}.mp4"
            imageio.mimsave(path, frames, fps=env.metadata["render_fps"])
    env.close()
    return {
        "per_target": {t: {k: float(np.mean(v)) if v else None for k, v in s.items()} for t, s in stats.items()},
        "success": float(np.mean([x for s in stats.values() for x in s["success"]])),
        "panel_contact": float(np.mean([x for s in stats.values() for x in s["panel_contact"]])),
        "disturbed": float(np.mean([x for s in stats.values() for x in s["disturbed"]])),
        # mean |a_t - a_(t-1)| per action component: lower = smoother commands
        "action_change": float(np.mean([x for s in stats.values() for x in s["action_change"]])),
        "tcp_speed_p95": float(np.mean([x for s in stats.values() for x in s["tcp_speed_p95"]])),
        "tcp_accel": float(np.mean([x for s in stats.values() for x in s["tcp_accel"]])),
        "peak_torque_median": np.median(peaks, axis=0).tolist(),
        "peak_torque_max": np.max(peaks, axis=0).tolist(),
    }


def record_showcase(policy: str, kind: str, path: Path, tries: int = 20, seed: int = 777) -> dict | None:
    """Save the smoothest successful stage-2 episode (lowest mean action change), two cameras side by side."""
    best = None
    env, _, act = make_env_and_policy(policy, kind=kind, stage=2)
    for i in range(tries):
        obs, info = env.reset(seed=seed + i)
        actions, done = [], False
        success_step = None
        while not done:
            actions.append(np.asarray(act(obs), dtype=np.float64))
            obs, _, terminated, truncated, info = env.step(actions[-1])
            done = terminated or truncated
            if info["success"] and success_step is None:
                success_step = len(actions)
        if success_step is not None:
            actions = actions[:success_step]
            change = float(np.abs(np.diff(actions, axis=0)).mean())
            if best is None or change < best[0]:
                best = (change, seed + i, info["target"])
    if best is None:
        return None
    renderers = [mujoco.Renderer(env.model, 480, 640) for _ in range(2)]
    obs, _ = env.reset(seed=best[1])
    frames, done, after_success = [], False, None
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs))
        if info["success"] and after_success is None:
            after_success = 0
        if after_success is not None:
            after_success += 1
        # Stop one second after the flip
        done = terminated or truncated or (after_success or 0) > env.metadata["render_fps"]
        row = []
        for renderer, camera in zip(renderers, ("overview", "closeup")):
            renderer.update_scene(env.data, camera)
            row.append(renderer.render())
        frames.append(np.concatenate(row, axis=1))
    frames += [frames[-1]] * env.metadata["render_fps"]  # hold the last frame for a second
    imageio.mimsave(path, frames, fps=env.metadata["render_fps"])
    for renderer in renderers:
        renderer.close()
    env.close()
    return {"path": str(path), "target": best[2], "action_change": best[0], "seed": best[1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", default="scripted", help="'scripted' or path to a model .zip")
    parser.add_argument("--kind", default="all", choices=sorted(KIND_TARGETS))
    parser.add_argument("--stage", type=int, default=2, choices=STAGES)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--max-videos", type=int, default=3)
    parser.add_argument("--camera", default="overview")
    args = parser.parse_args()

    r = evaluate(args.policy, args.kind, args.stage, args.episodes, args.seed, args.video,
                 args.max_videos, args.camera)
    print(f"\npolicy={args.policy} kind={args.kind} stage={args.stage} episodes={args.episodes}")
    print(f"{'target':28s} {'success':>8s} {'steps':>6s} {'touch':>6s} {'disturb':>8s}")
    for target, s in r["per_target"].items():
        steps = f"{s['steps']:.0f}" if s.get("steps") else "-"
        print(f"{target:28s} {s['success']:8.2f} {steps:>6s} {s['panel_contact']:6.2f} {s['disturbed']:8.2f}")
    print(f"{'overall':28s} {r['success']:8.2f}   mean |action change|: {r['action_change']:.3f}   "
          f"TCP speed p95: {r['tcp_speed_p95']:.2f} m/s   mean |TCP velocity change|: {r['tcp_accel']:.3f} m/s")
    print(f"\n{'joint':34s} {'median peak':>11s} {'max peak':>9s} {'limit':>6s}  (N*m)")
    for i, joint in enumerate(ARM_JOINTS):
        print(f"{joint:34s} {r['peak_torque_median'][i]:11.1f} {r['peak_torque_max'][i]:9.1f} "
              f"{ARM_TORQUE_LIMIT[i]:6.0f}")


if __name__ == "__main__":
    main()
