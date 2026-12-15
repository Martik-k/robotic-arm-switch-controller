"""Evaluate SAC and the scripted IK baseline on the same stage-2 panel poses, one CSV row per episode.

Run from `rl/`: `python -m scripts.final_eval` (about 2 minutes on CPU).

Every method sees the same episodes: eval seed i resets the panel pose, the arm start and the target
switch identically (the target is passed explicitly, so the pose RNG draws do not depend on the method).
Seeds 10000-10099 are not used in training (training and the overnight evaluation use other seeds).
Writes results/final_eval/{episodes.csv, eval_seeds.json, meta.json}; summarize with
`python -m scripts.summarize_final_eval`.
"""
import argparse
import csv
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np

from scripts.evaluate_panel import make_env_and_policy
from src.panel_env import PanelSwitchEnv, make_task

RL_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = RL_DIR / "results" / "final_eval"
MODELS = {
    "rotary": "models/sac_cartesian_rotary_s2_smooth/best_model.zip",
    "toggle": "models/sac_cartesian_toggle_s2_smooth/best_model.zip",
    "breaker": "models/sac_cartesian_breaker_s2_direct_smooth/best_model.zip",
}
FIELDS = ["method", "kind", "eval_seed", "train_seed", "target", "success", "time_to_flip_s",
          "touched_panel", "disturbed_others", "handle_moves"]


def handle_direction(env: PanelSwitchEnv, seed: int, target: str) -> str:
    """'up' or 'down': where the target handle moves from start to goal (separate env, no effect on the run)."""
    env.reset(seed=seed, options={"target": target})
    qa = env.switch_qadr[target]
    z = []
    for angle in (env._switch_start[target], env._switch_goal[target]):
        env.data.qpos[qa] = angle
        mujoco.mj_forward(env.model, env.data)
        z.append(env.handle_pos()[2])
    return "up" if z[1] > z[0] else "down"


def run_episode(env, scripted, act, seed: int, target: str) -> dict:
    obs, _ = env.reset(seed=seed, options={"target": target})
    # Target handle position right after reset: depends only on the seed, used to check that every
    # method saw the same scene
    start_handle = tuple(np.round(env.handle_pos(), 6))
    if scripted:
        scripted.reset()
    touched, steps, success_step, done = False, 0, None, False
    while not done:
        obs, _, terminated, truncated, info = env.step(np.asarray(act(obs), dtype=np.float64))
        steps += 1
        touched |= bool(info["panel_contact"])
        if info["success"] and success_step is None:
            success_step = steps
        done = terminated or truncated
    return {
        "success": int(success_step is not None),
        "time_to_flip_s": round(success_step * env.control_dt, 3) if success_step else "",
        "touched_panel": int(touched),
        "disturbed_others": int(info["disturbed"] > 0),
        "start_handle": start_handle,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--first-seed", type=int, default=10000)
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    (OUT_DIR / "eval_seeds.json").write_text(json.dumps(seeds))

    rows, poses = [], {}
    for kind, model in MODELS.items():
        targets = make_task(kind, 2).targets
        probe = PanelSwitchEnv(kind=kind, stage=2)
        direction = {s: handle_direction(probe, s, targets[i % len(targets)]) for i, s in enumerate(seeds)}
        probe.close()
        for method, spec in (("sac", str(RL_DIR / model)), ("scripted_ik", "scripted")):
            env, scripted, act = make_env_and_policy(spec, kind=kind, stage=2)
            t0 = time.time()
            for i, seed in enumerate(seeds):
                target = targets[i % len(targets)]
                row = run_episode(env, scripted, act, seed, target)
                pose = row.pop("start_handle")
                if poses.setdefault((kind, seed), pose) != pose:
                    raise RuntimeError(f"{kind} seed {seed}: methods saw different panel poses")
                rows.append({"method": method, "kind": kind, "eval_seed": seed, "train_seed": 0,
                             "target": target, **row, "handle_moves": direction[seed]})
            env.close()
            ok = sum(r["success"] for r in rows if r["method"] == method and r["kind"] == kind)
            print(f"{kind:8s} {method:12s} {ok}/{len(seeds)}  ({time.time() - t0:.0f} s)")

    with open(OUT_DIR / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=RL_DIR).stdout.strip()
    meta = {
        "git_commit": commit,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("mujoco", "gymnasium", "stable_baselines3", "torch", "numpy")},
        "models": MODELS,
        "stage": 2,
        "deterministic_policy": True,
        "train_seeds_per_kind": 1,
        "episodes_per_method_and_kind": args.episodes,
        "target_rule": "targets of the kind in turn: target = targets[i % len(targets)]",
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT_DIR / 'episodes.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
