"""3D Perception Localization Error vs. Stage-2 RL Manipulation Success Ablation Benchmark.

Evaluates `LatchedSwitchTracker` + Stage-2 Cartesian SAC specialist policies (`rotary` and `toggle`)
across increasing 3D target handle localization error levels (`0 mm` oracle up to `56 mm` single-view
monocular error). Demonstrates quantitatively why active 2-view wrist stereo (`2.02 mm` mean 3D error)
is required for reliable closed-loop switch actuation on randomized Stage-2 ERC panels.

Saves:
  - `rl/results/localization_noise_ablation.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

RL_DIR = Path(__file__).resolve().parent.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from src.panel_env import PanelSwitchEnv  # noqa: E402
from src.perception_bridge import DetectedSwitch3D  # noqa: E402
from src.perception_wrapper import LatchedSwitchTracker, resolve_specialist_models  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=30, help="Episodes per noise level per switch kind")
    args = parser.parse_args()

    error_magnitudes_mm = [0.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 56.0]
    model_paths = resolve_specialist_models(RL_DIR)
    models = {
        "rotary": SAC.load(str(model_paths["rotary"]), device="cpu"),
        "toggle": SAC.load(str(model_paths["toggle"]), device="cpu"),
    }

    results: dict[str, list[dict[str, float]]] = {"rotary": [], "toggle": []}
    print("=" * 78)
    print(f"3D LOCALIZATION ERROR vs. STAGE-2 SAC SUCCESS ({args.episodes} eps/level)")
    print("=" * 78)

    for kind in ("rotary", "toggle"):
        env = PanelSwitchEnv(kind=kind, stage=2, action_mode="cartesian")
        rng = np.random.default_rng(2026)
        for err_mm in error_magnitudes_mm:
            err_m = err_mm / 1000.0
            successes = 0
            disturbed_eps = 0
            for ep in range(args.episodes):
                env.reset(seed=500 + ep)
                true_h0 = env.handle_pos(env.target).copy()
                true_h1 = env._handle_goal.copy()
                true_n = env.panel_normal().copy()

                if err_m > 0.0:
                    vec = rng.normal(size=3)
                    vec /= np.linalg.norm(vec) + 1e-12
                    offset = err_m * vec
                else:
                    offset = np.zeros(3)

                synth_det = DetectedSwitch3D(
                    class_name=f"{kind}_off",
                    kind=kind,
                    state="off",
                    index_in_row=0,
                    confidence=0.98,
                    center_pos=true_h0 + offset,
                    handle_pos=true_h0 + offset,
                    handle_goal=true_h1 + offset,
                    num_views=2,
                    bbox_xyxy=[0.0, 0.0, 10.0, 10.0],
                )
                tracker = LatchedSwitchTracker(
                    synth_det,
                    true_n,
                    depth_bias_m=0.0,
                    use_kinematic_progress=True,
                )

                ep_ok = False
                ep_dist = False
                for _ in range(110):
                    obs = tracker.build_obs(env)
                    act, _ = models[kind].predict(obs, deterministic=True)
                    _, _, terminated, truncated, info = env.step(act)
                    if info.get("success", False):
                        ep_ok = True
                    if info.get("disturbed", 0) > 0:
                        ep_dist = True
                    if terminated or truncated:
                        break

                successes += int(ep_ok)
                disturbed_eps += int(ep_dist)

            sr = successes / args.episodes
            dr = disturbed_eps / args.episodes
            results[kind].append({
                "error_3d_mm": err_mm,
                "success_rate": round(sr, 4),
                "disturb_rate": round(dr, 4),
                "episodes": args.episodes,
            })
            print(f"  {kind:<8} | 3D error = {err_mm:5.1f} mm -> success = {sr*100:5.1f}% | disturb = {dr*100:4.1f}%")
        env.close()

    out_dir = RL_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "localization_noise_ablation.json"
    payload = {
        "episodes_per_point": args.episodes,
        "error_magnitudes_mm": error_magnitudes_mm,
        "reference_methods_mm": {
            "two_view_wrist_stereo_mean_mm": 2.02,
            "single_view_box_depth_mean_mm": 56.08,
        },
        "curves": results,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("-" * 78)
    print(f"Saved ablation summary: {out_json}")


if __name__ == "__main__":
    main()
