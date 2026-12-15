"""Measure the per-step compute time of the action part: SAC forward pass and the Cartesian IK.

Run from `rl/`: `python -m scripts.measure_step_latency`. Writes results/final_eval/latency.json.
Only the policy + IK of one 40 ms control step are timed (CPU, batch of 1); camera rendering,
YOLO and the physics simulation are not included.
"""
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_panel import make_env_and_policy
from scripts.final_eval import MODELS

OUT = Path(__file__).resolve().parent.parent / "results" / "final_eval" / "latency.json"


def main(steps: int = 500) -> None:
    model_path = str(Path(__file__).resolve().parent.parent / MODELS["toggle"])
    env, _, _ = make_env_and_policy(model_path, kind="toggle", stage=2)
    from scripts.evaluate_panel import load_model
    model = load_model(model_path)
    obs, _ = env.reset(seed=0)
    policy_ms, ik_ms = [], []
    for k in range(steps):
        t0 = time.perf_counter()
        action, _ = model.predict(obs, deterministic=True)
        t1 = time.perf_counter()
        env._cartesian_to_joint(np.asarray(action, dtype=np.float64))
        t2 = time.perf_counter()
        if k >= 20:  # skip warm-up
            policy_ms.append(1e3 * (t1 - t0))
            ik_ms.append(1e3 * (t2 - t1))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset(seed=k)

    def stats(x):
        return {"median_ms": round(float(np.median(x)), 3), "p95_ms": round(float(np.percentile(x, 95)), 3)}
    result = {
        "sac_forward": stats(policy_ms),
        "cartesian_ik": stats(ik_ms),
        "control_period_ms": round(1e3 * env.control_dt, 1),
        "measured_steps": len(policy_ms),
        "device": "cpu",
        "cpu": platform.processor() or platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "not_included": "camera rendering, YOLO, simulation",
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
