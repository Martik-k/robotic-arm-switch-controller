"""Train SAC or PPO on the panel switch task (run with `python -m scripts.train`).

Examples:
  python -m scripts.train --algo sac --level 0 --steps 300000
  # curriculum: continue from the previous level's best model
  python -m scripts.train --algo sac --level 1 --steps 500000 --init models/sac_level0_seed0/best_model.zip

Outputs: models/<run>/ (best_model.zip by eval success, final_model.zip, checkpoints, config.json)
and TensorBoard logs in runs/ (`tensorboard --logdir runs`). SB3 logs rollout/success_rate from
info["is_success"] and EvalCallback logs eval/success_rate.
"""
import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.envs import make_panel_env

ROOT = Path(__file__).resolve().parent.parent
ALGOS = {"sac": SAC, "ppo": PPO}

HYPERPARAMS = {
    "sac": dict(learning_rate=3e-4, buffer_size=1_000_000, batch_size=256, gamma=0.99, tau=0.005,
                learning_starts=10_000, train_freq=1, policy_kwargs=dict(net_arch=[256, 256])),
    "ppo": dict(learning_rate=3e-4, n_steps=1024, batch_size=2048, n_epochs=10, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=ALGOS, default="sac")
    parser.add_argument("--level", type=int, default=0, help="curriculum level, see src/panel_env.LEVELS")
    parser.add_argument("--steps", type=int, default=300_000, help="total environment steps")
    parser.add_argument("--n-envs", type=int, default=None, help="parallel envs (default: sac 4, ppo 16)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", type=Path, help="model .zip to continue training from (curriculum)")
    parser.add_argument("--eval-freq", type=int, default=20_000, help="evaluate every N env steps")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--run-name", help="default: <algo>_level<level>_seed<seed>")
    args = parser.parse_args()

    n_envs = args.n_envs or (4 if args.algo == "sac" else 16)
    run_name = args.run_name or f"{args.algo}_level{args.level}_seed{args.seed}"
    model_dir = ROOT / "models" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and args.algo == "sac" else "cpu"

    env_kwargs = dict(level=args.level)
    env = make_vec_env(make_panel_env, n_envs=n_envs, seed=args.seed, env_kwargs=env_kwargs,
                       vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_panel_env, n_envs=1, seed=args.seed + 10_000, env_kwargs=env_kwargs)

    algo = ALGOS[args.algo]
    hyper = dict(HYPERPARAMS[args.algo])
    if args.algo == "sac":
        hyper["gradient_steps"] = n_envs  # one gradient step per transition
    if args.init:
        model = algo.load(args.init, env=env, device=device, tensorboard_log=str(ROOT / "runs"))
        print(f"continuing from {args.init}")
    else:
        model = algo("MlpPolicy", env, seed=args.seed, device=device, verbose=1,
                     tensorboard_log=str(ROOT / "runs"), **hyper)

    (model_dir / "config.json").write_text(json.dumps(
        {**vars(args), "init": str(args.init) if args.init else None, "n_envs": n_envs,
         "device": device, "hyperparams": {k: str(v) for k, v in hyper.items()}}, indent=2))

    callbacks = [
        # SB3 callback frequencies count vec-env steps (n_envs transitions each)
        EvalCallback(eval_env, n_eval_episodes=args.eval_episodes, eval_freq=max(args.eval_freq // n_envs, 1),
                     best_model_save_path=str(model_dir), log_path=str(model_dir), deterministic=True),
        CheckpointCallback(save_freq=max(100_000 // n_envs, 1), save_path=str(model_dir / "checkpoints"),
                           name_prefix=args.algo),
    ]
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name=run_name,
                reset_num_timesteps=not args.init)
    model.save(model_dir / "final_model")
    print(f"saved {model_dir.relative_to(ROOT)}/final_model.zip and best_model.zip")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
