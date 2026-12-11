"""Train SAC or PPO on the panel switch task (run with `python -m scripts.train_panel`).

Examples:
  python -m scripts.train_panel --kind toggle --stage 0 --steps 300000
  # curriculum: continue from the previous stage's best model, stop at a wall-clock deadline
  python -m scripts.train_panel --kind toggle --stage 1 --init models/sac_cartesian_toggle_s0/best_model.zip --until 07:30

Outputs: models/<run>/ (best_model.zip by eval success, final_model.zip, checkpoints, config.json,
evaluations.npz) and TensorBoard logs in runs/ (`tensorboard --logdir runs`).
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.envs import make_panel_env
from src.panel_env import PanelSwitchEnv
from src.scripted import ScriptedSwitchPolicy
from src.panel_env import ACTION_MODES, KIND_TARGETS, STAGES, RewardWeights

ROOT = Path(__file__).resolve().parent.parent
ALGOS = {"sac": SAC, "ppo": PPO}

HYPERPARAMS = {
    # 0.5 gradient steps per transition with a larger batch: the learner loop is CPU-bound
    "sac": dict(learning_rate=3e-4, buffer_size=1_000_000, batch_size=512, gamma=0.99, tau=0.005,
                learning_starts=10_000, train_freq=1, policy_kwargs=dict(net_arch=[256, 256])),
    "ppo": dict(learning_rate=3e-4, n_steps=1024, batch_size=2048, n_epochs=10, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5)),
}


class StopCallback(BaseCallback):
    """Stop at a wall-clock deadline, or once the eval success rate reaches a target."""

    def __init__(self, deadline: float | None, eval_cb: EvalCallback, target_success: float | None):
        super().__init__()
        self.deadline, self.eval_cb, self.target_success = deadline, eval_cb, target_success

    def _on_step(self) -> bool:
        if self.deadline is not None and time.time() >= self.deadline:
            print("deadline reached, stopping")
            return False
        success = self.eval_cb.evaluations_successes
        if self.target_success is not None and success and \
                sum(success[-1]) / len(success[-1]) >= self.target_success:
            print(f"eval success >= {self.target_success}, stopping")
            return False
        return True


def add_demonstrations(model, env_kwargs: dict, episodes: int, noise: float, seed: int) -> tuple:
    """Put scripted-controller episodes (with action noise) into the SAC replay buffer.

    Random exploration rarely brings the jaw onto a handle; successful episodes in the buffer give
    the critic a reward signal to start from (SAC from demonstrations).
    """
    buffer = model.replay_buffer
    envs = [PanelSwitchEnv(**env_kwargs) for _ in range(buffer.n_envs)]
    policies = [ScriptedSwitchPolicy(e) for e in envs]
    rng = np.random.default_rng(seed)
    obs = [e.reset(seed=seed + i)[0] for i, e in enumerate(envs)]
    finished, successes = 0, 0
    flipped = [False] * len(envs)
    while finished < episodes:
        step = {"next_obs": [], "action": [], "reward": [], "done": [], "info": []}
        current = [o.copy() for o in obs]
        for i, (e, p) in enumerate(zip(envs, policies)):
            a = np.clip(p.act() + rng.normal(0, noise, e.action_space.shape), -1, 1).astype(np.float32)
            o, r, terminated, truncated, info = e.step(a)
            for key, value in zip(step, (o, a, r, terminated or truncated,
                                         {"TimeLimit.truncated": truncated and not terminated})):
                step[key].append(value)
            obs[i] = o
            flipped[i] |= bool(info["success"])
            if terminated or truncated:
                finished += 1
                successes += flipped[i]
                flipped[i] = False
                obs[i] = e.reset(seed=seed + 1000 + finished)[0]
                p.reset()
        buffer.add(np.array(current), np.array(step["next_obs"]), np.array(step["action"]),
                   np.array(step["reward"]), np.array(step["done"]), step["info"])
    return finished, successes


def parse_deadline(text: str) -> float:
    """'HH:MM' -> unix time of the next such moment."""
    now = dt.datetime.now()
    hour, minute = map(int, text.split(":"))
    moment = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if moment <= now:
        moment += dt.timedelta(days=1)
    return moment.timestamp()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=ALGOS, default="sac")
    parser.add_argument("--kind", choices=sorted(KIND_TARGETS), default="toggle")
    parser.add_argument("--stage", type=int, choices=STAGES, default=0)
    parser.add_argument("--action-mode", choices=ACTION_MODES, default="cartesian")
    parser.add_argument("--steps", type=int, default=100_000_000, help="max environment steps")
    parser.add_argument("--until", help="stop at this local time, HH:MM")
    parser.add_argument("--until-ts", type=float, help="stop at this unix time")
    parser.add_argument("--target-success", type=float, help="stop once eval success reaches this")
    parser.add_argument("--n-envs", type=int, default=None, help="parallel envs (default: sac 8, ppo 16)")
    parser.add_argument("--action-rate-weight", type=float, help="override RewardWeights.action_rate")
    parser.add_argument("--torque-weight", type=float, help="override RewardWeights.torque")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", type=Path, help="model .zip to continue training from (curriculum)")
    parser.add_argument("--eval-freq", type=int, default=20_000, help="evaluate every N env steps")
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--demo-episodes", type=int, default=120,
                        help="scripted episodes put in the SAC replay buffer before training (0 = off)")
    parser.add_argument("--demo-noise", type=float, default=0.1)
    parser.add_argument("--run-name", help="default: <algo>_<action mode>_<kind>_s<stage>")
    args = parser.parse_args()

    torch.set_num_threads(args.torch_threads)
    n_envs = args.n_envs or (8 if args.algo == "sac" else 16)
    run_name = args.run_name or f"{args.algo}_{args.action_mode}_{args.kind}_s{args.stage}"
    model_dir = ROOT / "models" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and args.algo == "sac" else "cpu"

    weights = RewardWeights()
    if args.action_rate_weight is not None:
        weights.action_rate = args.action_rate_weight
    if args.torque_weight is not None:
        weights.torque = args.torque_weight
    env_kwargs = dict(kind=args.kind, stage=args.stage, action_mode=args.action_mode, reward_weights=weights)
    env = make_vec_env(make_panel_env, n_envs=n_envs, seed=args.seed, env_kwargs=env_kwargs,
                       vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_panel_env, n_envs=1, seed=args.seed + 10_000, env_kwargs=env_kwargs)

    algo = ALGOS[args.algo]
    hyper = dict(HYPERPARAMS[args.algo])
    if args.algo == "sac":
        hyper["gradient_steps"] = max(1, n_envs // 2)
    if args.init:
        model = algo.load(args.init, env=env, device=device, tensorboard_log=str(ROOT / "runs"))
        print(f"continuing from {args.init}")
    else:
        model = algo("MlpPolicy", env, seed=args.seed, device=device, verbose=1,
                     tensorboard_log=str(ROOT / "runs"), **hyper)

    if args.algo == "sac" and args.demo_episodes > 0:
        done, ok = add_demonstrations(model, env_kwargs, args.demo_episodes, args.demo_noise, args.seed + 500)
        print(f"added {done} scripted demonstration episodes ({ok} successful) to the replay buffer")

    (model_dir / "config.json").write_text(json.dumps(
        {**vars(args), "init": str(args.init) if args.init else None, "n_envs": n_envs,
         "device": device, "reward_weights": vars(weights), "hyperparams": {k: str(v) for k, v in hyper.items()}}, indent=2))

    # SB3 callback frequencies count vec-env steps (n_envs transitions each)
    eval_cb = EvalCallback(eval_env, n_eval_episodes=args.eval_episodes,
                           eval_freq=max(args.eval_freq // n_envs, 1), best_model_save_path=str(model_dir),
                           log_path=str(model_dir), deterministic=True)
    callbacks = [
        eval_cb,
        CheckpointCallback(save_freq=max(200_000 // n_envs, 1), save_path=str(model_dir / "checkpoints"),
                           name_prefix=args.algo),
        StopCallback(args.until_ts or (parse_deadline(args.until) if args.until else None), eval_cb,
                     args.target_success),
    ]
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name=run_name,
                reset_num_timesteps=not args.init)
    model.save(model_dir / "final_model")
    if not (model_dir / "best_model.zip").exists():
        model.save(model_dir / "best_model")
    print(f"saved {model_dir.relative_to(ROOT)}/final_model.zip and best_model.zip")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
