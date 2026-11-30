"""Sanity-check the panel environment (run with `python -m scripts.check_panel_env`).

- gymnasium's check_env on every curriculum level, with warnings turned into errors;
- a random-action episode per level (reward scale, info keys, speed);
- one render per camera into results/.
"""
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
from gymnasium.utils.env_checker import check_env

from src.envs import make_panel_env
from src.panel_env import LEVELS, PanelSwitchEnv

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CAMERAS = ["overview", "side", "panel_front", "wrist"]


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    for level in LEVELS:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_env(PanelSwitchEnv(level=level), skip_render_check=True)

        env = make_panel_env(level)
        obs, info = env.reset(seed=level)
        start, total, steps = time.time(), 0.0, 0
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total += reward
            steps += 1
            done = terminated or truncated
        print(f"level {level}: check_env ok, random episode: {steps} steps, return {total:.1f}, "
              f"is_success={info['is_success']}, target={info['target']}, "
              f"{steps / (time.time() - start):.0f} steps/s")
    print(f"obs shape {obs.shape} dtype {obs.dtype}; info keys {sorted(info)}")

    for camera in CAMERAS:
        env = PanelSwitchEnv(level=0, render_mode="rgb_array", camera=camera)
        env.reset(seed=0)
        path = RESULTS_DIR / f"panel_{camera}.png"
        imageio.imwrite(path, env.render())
        env.close()
        print(f"saved {path.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
