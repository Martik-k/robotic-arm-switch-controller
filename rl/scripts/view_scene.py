"""Open the arm + panel scene in the interactive MuJoCo viewer (run with `python -m scripts.view_scene`).

Modes:
  free      (default) physics runs, you move the arm with the actuator sliders
            (right panel -> Control) and poke things with the mouse
  scripted  the scripted IK controller flips switches, episode after episode
  policy    a trained SB3 model (--model path/to/model.zip) acts

Examples:
  python -m scripts.view_scene
  python -m scripts.view_scene --mode scripted --kind all --stage 2
  python -m scripts.view_scene --mode policy --model models/sac_cartesian_toggle_s2/best_model.zip --kind toggle --stage 2

Viewer controls: left drag rotate, right drag move, scroll zoom, double-click a body to select it,
Ctrl + right drag pushes the selected body (e.g. a switch handle), Space pauses, Backspace resets.
Number keys toggle geom groups: 1 = visual meshes, 3 = collision shapes used for contacts
(red boxes) and the TCP / handle sites. In the scripted/policy modes the env drives the arm,
so the actuator sliders have no effect there.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from src.panel_env import KIND_TARGETS, STAGES, PanelSwitchEnv

COLLISION_RGBA = (1.0, 0.2, 0.2, 0.5)


def show_collision_shapes(model: mujoco.MjModel) -> None:
    """Give the invisible group-3 collision boxes a colour, so key 3 shows them."""
    for g in range(model.ngeom):
        if model.geom_group[g] == 3 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            model.geom_rgba[g] = COLLISION_RGBA


def make_env_and_actor(args):
    """Return (env, reset callback, act(obs)); act is None in free mode."""
    if args.mode == "free":
        return PanelSwitchEnv(kind=args.kind, stage=args.stage), None, None
    from scripts.evaluate_panel import make_env_and_policy

    spec = "scripted" if args.mode == "scripted" else str(args.model)
    env, scripted, act = make_env_and_policy(spec, kind=args.kind, stage=args.stage)
    return env, (scripted.reset if scripted else (lambda: None)), act


def describe_switches(env: PanelSwitchEnv) -> str:
    """Switch angles as % of travel from the lower limit; breakers summarized as a count."""
    parts, breakers_up = [], 0
    for name in env.switch_names:
        lo, hi = env.switch_range[name]
        frac = (env.data.qpos[env.switch_qadr[name]] - lo) / (hi - lo)
        if env.switch_kind[name] == "breaker":
            breakers_up += frac > 0.5
        else:
            parts.append(f"{name.replace('panel_', '').replace('_joint', '')}={100 * frac:3.0f}%")
    n_breakers = sum(env.switch_kind[n] == "breaker" for n in env.switch_names)
    parts.append(f"breakers>50%: {breakers_up}/{n_breakers}")
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["free", "scripted", "policy"], default="free")
    parser.add_argument("--kind", default="all", choices=sorted(KIND_TARGETS))
    parser.add_argument("--stage", type=int, default=2, choices=STAGES)
    parser.add_argument("--model", help="SB3 model .zip for --mode policy")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "policy" and not args.model:
        parser.error("--mode policy needs --model")

    env, reset_actor, act = make_env_and_actor(args)
    show_collision_shapes(env.model)
    m, d = env.model, env.data

    episode = 0
    obs, info = env.reset(seed=args.seed)
    if reset_actor:
        reset_actor()
    print(f"target: {info['target']}")

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = [0.05, -0.3, 0.2]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.2, -40, -20
        last_print, flipped = 0.0, False
        while viewer.is_running():
            start = time.time()
            with viewer.lock():
                if act is None:
                    env._simulate()  # free mode: the sliders set the arm targets
                else:
                    obs, _, terminated, truncated, info = env.step(act(obs))
                    flipped = flipped or info["success"]
                    if terminated or truncated:
                        print(f"episode {episode}: target {info['target']} "
                              f"{'SUCCESS' if flipped else 'fail'}")
                        flipped = False
                        time.sleep(1.0)
                        episode += 1
                        obs, info = env.reset(seed=args.seed + episode)
                        reset_actor()
                        print(f"target: {info['target']}")
            viewer.sync()
            if time.time() - last_print > 2.0:
                print(describe_switches(env), f"| tcp {np.round(env.tcp_pos(), 3)}")
                last_print = time.time()
            time.sleep(max(0.0, env.control_dt - (time.time() - start)))


if __name__ == "__main__":
    main()
