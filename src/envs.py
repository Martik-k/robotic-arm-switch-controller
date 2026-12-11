"""Factories for wrapped environments: Meta-World tasks and the Indomitus panel task."""
import gymnasium as gym

from src.wrappers import Float32Obs, IsSuccess


def make_env(env_name: str, seed: int, **kwargs) -> gym.Env:
    """Create a Meta-World task wrapped for SB3; `seed` selects the set of object positions."""
    import metaworld  # noqa: F401  (importing registers the Meta-World envs in gymnasium)

    # The passive checker only warns about Meta-World's inexact bounds, which Float32Obs fixes
    env = gym.make(
        "Meta-World/MT1", env_name=env_name, seed=seed, disable_env_checker=True, **kwargs
    )
    return IsSuccess(Float32Obs(env))


def make_panel_env(kind: str = "toggle", stage: int = 0, **kwargs) -> gym.Env:
    """Create the Indomitus arm + ERC panel switch task (see src/panel_env.py) wrapped for SB3."""
    from src.panel_env import PanelSwitchEnv

    return IsSuccess(PanelSwitchEnv(kind=kind, stage=stage, **kwargs))
