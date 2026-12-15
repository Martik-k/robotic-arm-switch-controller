"""Copy the eval success curves of the panel training runs into results/final_eval/training_curves.csv.

Run from `rl/`: `python -m scripts.export_training_curves --runs-dir models --runs-dir ~/rl_models_archive`.
Reads `<run>/evaluations.npz` (SB3 EvalCallback: success rate over 30 episodes on the run's own
stage) and `<run>/config.json`. Model folders are not in git, so the curves are kept as a CSV.
Env steps are cumulative: a run started from another model continues its step count.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "results" / "final_eval" / "training_curves.csv"
# The runs that lead to the final models, plus the comparisons shown on the slides
RUNS = {
    "sac_joint_toggle_s0": "joint actions",
    "sac_cartesian_toggle_s0": "main", "sac_cartesian_toggle_s1": "main", "sac_cartesian_toggle_s2": "main",
    "sac_cartesian_toggle_s2_smooth": "smooth fine-tune",
    "sac_cartesian_rotary_s0": "main", "sac_cartesian_rotary_s1": "main", "sac_cartesian_rotary_s2": "main",
    "sac_cartesian_rotary_s2_smooth": "smooth fine-tune",
    "sac_cartesian_breaker_s0": "from scratch", "sac_cartesian_breaker_s1": "from scratch",
    "sac_cartesian_breaker_s2": "from scratch",
    "sac_cartesian_breaker_s1_from_toggle": "main", "sac_cartesian_breaker_s2_from_toggle": "main",
    "sac_cartesian_breaker_s2_direct_smooth": "smooth fine-tune",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", action="append", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for run, phase in RUNS.items():
        folder = next((d.expanduser() / run for d in args.runs_dir if (d.expanduser() / run / "evaluations.npz").exists()), None)
        if folder is None:
            raise FileNotFoundError(f"{run}/evaluations.npz not found in {args.runs_dir}")
        z = np.load(folder / "evaluations.npz")
        cfg = json.loads((folder / "config.json").read_text())
        for step, succ in zip(z["timesteps"], z["successes"].mean(axis=1)):
            rows.append({"run": run, "kind": cfg["kind"], "stage": cfg["stage"], "action_mode": cfg["action_mode"],
                         "phase": phase, "env_steps": int(step), "success": round(float(succ), 4),
                         "init": Path(cfg["init"]).parent.name if cfg.get("init") else ""})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows from {len(RUNS)} runs)")


if __name__ == "__main__":
    main()
