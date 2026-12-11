"""Train one specialist policy per switch kind until a deadline, then evaluate everything.

Run with `python -m scripts.run_overnight --until 07:30`.

Each kind (toggle, rotary, breaker) runs in parallel through stages 0 -> 1 -> 2 (see
src/panel_env.make_task); every stage continues from the previous stage's best model. Stages 0 and
1 end early once the eval success rate reaches --target-success, otherwise after their share of the
remaining time; stage 2 trains until the deadline minus the time reserved for evaluation.
Optionally a joint-space run on toggle stage 0 is trained alongside, for comparison.

Progress: logs/overnight_status.json and logs/<run>.log. Results: results/overnight_summary.md
(+ .json) and videos in results/.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from scripts.evaluate_panel import evaluate, record_showcase
from scripts.train_panel import parse_deadline
from src.scene import ARM_JOINTS, ARM_TORQUE_LIMIT

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
STAGE_TIME_SHARE = {0: 0.2, 1: 0.35}  # of the remaining training time at the start of the stage
# Stage 2 polishes the motion: stronger penalties on jerky commands and on motor torque
SMOOTH_WEIGHTS = ["--action-rate-weight", "0.2", "--torque-weight", "1.0"]

status: dict = {}
status_lock = threading.Lock()


def set_status(key: str, **fields) -> None:
    with status_lock:
        status.setdefault(key, {}).update(fields, updated=time.strftime("%H:%M:%S"))
        (LOGS / "overnight_status.json").write_text(json.dumps(status, indent=2))


def eval_curve(run: str) -> list:
    """(timesteps, success rate) pairs from EvalCallback's evaluations.npz."""
    path = ROOT / "models" / run / "evaluations.npz"
    if not path.exists():
        return []
    data = np.load(path)
    return [(int(t), float(np.mean(s))) for t, s in zip(data["timesteps"], data["successes"])]


def train(run: str, args: list, until_ts: float, attempts: int = 2) -> bool:
    cmd = [sys.executable, "-m", "scripts.train_panel", "--run-name", run, "--until-ts", str(until_ts), *args]
    for attempt in range(1, attempts + 1):
        set_status(run, state="running", attempt=attempt, until=time.strftime("%H:%M", time.localtime(until_ts)))
        with open(LOGS / f"{run}.log", "a") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        curve = eval_curve(run)
        set_status(run, state="done" if code == 0 else f"failed ({code})",
                   last_eval=curve[-1] if curve else None,
                   best_eval=max((s for _, s in curve), default=None))
        if code == 0:
            return True
        if time.time() >= until_ts:
            break
    return False


def run_kind(kind: str, mode: str, train_end: float, target_success: float, results: dict,
             start_stage: int = 0, init: Path | None = None, tag: str = "") -> None:
    for stage in range(start_stage, 3):
        now = time.time()
        if now >= train_end - 60:
            break
        until = train_end if stage == 2 else now + STAGE_TIME_SHARE[stage] * (train_end - now)
        run = f"sac_{mode}_{kind}_s{stage}{tag}"
        args = ["--kind", kind, "--stage", str(stage), "--action-mode", mode]
        if stage < 2:
            args += ["--target-success", str(target_success)]
        else:
            args += SMOOTH_WEIGHTS
        if init:
            args += ["--init", str(init)]
        if not train(run, args, until):
            set_status(f"{kind}", state=f"stopped at stage {stage}")
            break
        init = ROOT / "models" / run / "best_model.zip"
        results[kind] = {"stage": stage, "run": run, "model": str(init)}
        set_status(f"{kind}", state=f"finished stage {stage}")


def summarize(results: dict, mode: str, compare_run: str | None, episodes: int, tag: str = "") -> None:
    summary = {"kinds": {}, "comparison": {}}
    lines = ["# Overnight training summary", "", f"Finished {time.strftime('%Y-%m-%d %H:%M')}. "
             f"Action mode: {mode}. Evaluation on stage 2 of each kind ({episodes} episodes, "
             "randomized panel pose).", "",
             "| Kind | Last stage trained | RL success | Scripted IK success | RL touches panel | "
             "RL disturbs others | RL mean action change | RL TCP speed p95 | RL mean TCP velocity change |",
             "|---|---|---|---|---|---|---|---|---|"]
    for kind, info in results.items():
        set_status("evaluation", state=f"evaluating {kind}")
        rl = evaluate(info["model"], kind, 2, episodes, video=True, max_videos=3, camera="closeup")
        scripted = evaluate("scripted", kind, 2, episodes)
        curves = {f"s{s}": eval_curve(f"sac_{mode}_{kind}_s{s}{tag}") for s in (0, 1, 2)}
        summary["kinds"][kind] = {**info, "rl": rl, "scripted": scripted, "curves": curves}
        lines.append(f"| {kind} | {info['stage']} | {rl['success']:.2f} | {scripted['success']:.2f} | "
                     f"{rl['panel_contact']:.2f} | {rl['disturbed']:.2f} | {rl['action_change']:.3f} | "
                     f"{rl['tcp_speed_p95']:.2f} m/s | {rl['tcp_accel']:.3f} m/s |")

    lines += ["", "Peak motor torque of the RL policies (median over episodes / max), N*m:", "",
              "| Joint | Limit | " + " | ".join(results) + " |", "|---|---|" + "---|" * len(results)]
    for i, joint in enumerate(ARM_JOINTS):
        cells = [f"{summary['kinds'][k]['rl']['peak_torque_median'][i]:.1f} / "
                 f"{summary['kinds'][k]['rl']['peak_torque_max'][i]:.1f}" for k in results]
        lines.append(f"| {joint} | {ARM_TORQUE_LIMIT[i]:.0f} | " + " | ".join(cells) + " |")

    lines += ["", "Eval success during training (env steps: success rate):", ""]
    for kind in results:
        for stage, curve in summary["kinds"][kind]["curves"].items():
            if curve:
                pts = ", ".join(f"{t // 1000}k: {s:.2f}" for t, s in curve[:: max(1, len(curve) // 12)])
                lines.append(f"- {kind} {stage}: {pts}")

    if compare_run:
        joint_curve, cart_curve = eval_curve(compare_run), eval_curve(f"sac_{mode}_toggle_s0")
        summary["comparison"] = {"joint": joint_curve, mode: cart_curve}

        def steps_to(curve, level=0.9):
            return next((t for t, s in curve if s >= level), None)
        lines += ["", "## Joint-space vs Cartesian actions (toggle, stage 0)", "",
                  "| Action mode | Env steps to 90 % eval success | Best eval success |", "|---|---|---|"]
        for name, curve in (("joint", joint_curve), (mode, cart_curve)):
            reached = steps_to(curve)
            best = max((s for _, s in curve), default=0.0)
            lines.append(f"| {name} | {reached if reached is not None else 'not reached'} | {best:.2f} |")

    # Showcase: the smoothest successful episode of the most successful specialist
    if summary["kinds"]:
        best_kind = max(summary["kinds"], key=lambda k: summary["kinds"][k]["rl"]["success"])
        set_status("evaluation", state=f"recording showcase ({best_kind})")
        show = record_showcase(results[best_kind]["model"], best_kind,
                               ROOT / "results" / f"showcase_{best_kind}.mp4")
        summary["showcase"] = show
        lines += ["", "## Showcase", "", f"`results/showcase_{best_kind}.mp4`: " + (
            f"{show['target']}, mean action change {show['action_change']:.3f}" if show
            else "no successful episode to record")]

    (ROOT / "results" / "overnight_summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "results" / "overnight_summary.md").write_text("\n".join(lines) + "\n")
    set_status("evaluation", state="done")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until", required=True, help="local time HH:MM when everything must be done")
    parser.add_argument("--kinds", nargs="+", default=["toggle", "rotary", "breaker"])
    parser.add_argument("--action-mode", default="cartesian")
    parser.add_argument("--target-success", type=float, default=0.9)
    parser.add_argument("--compare-joint-minutes", type=float, default=120,
                        help="train a joint-space toggle stage 0 run this long (0 = off)")
    parser.add_argument("--eval-reserve-minutes", type=float, default=25)
    parser.add_argument("--eval-episodes", type=int, default=60)
    parser.add_argument("--resume", nargs="*", default=[], metavar="KIND=STAGE:MODEL",
                        help="start a kind at this stage from this model, e.g. toggle=2:models/x/best_model.zip")
    parser.add_argument("--tag", default="", help="suffix for run names, e.g. _smooth")
    args = parser.parse_args()

    LOGS.mkdir(exist_ok=True)
    deadline = parse_deadline(args.until)
    train_end = deadline - 60 * args.eval_reserve_minutes
    set_status("pipeline", state="training", started=time.strftime("%H:%M"),
               train_end=time.strftime("%H:%M", time.localtime(train_end)), deadline=args.until)

    results: dict = {}
    resume = {}
    for item in args.resume:
        kind, rest = item.split("=", 1)
        stage, model = rest.split(":", 1)
        resume[kind] = (int(stage), ROOT / model)
    threads = [threading.Thread(target=run_kind, args=(
        k, args.action_mode, train_end, args.target_success, results,
        *resume.get(k, (0, None)), args.tag)) for k in args.kinds]
    compare_run = None
    if args.compare_joint_minutes > 0:
        compare_run = "sac_joint_toggle_s0"
        until = min(train_end, time.time() + 60 * args.compare_joint_minutes)
        threads.append(threading.Thread(target=train, args=(
            compare_run, ["--kind", "toggle", "--stage", "0", "--action-mode", "joint"], until)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    set_status("pipeline", state="evaluating")
    summarize(results, args.action_mode, compare_run, args.eval_episodes, args.tag)
    set_status("pipeline", state="finished")


if __name__ == "__main__":
    main()
