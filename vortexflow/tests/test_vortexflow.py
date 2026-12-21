import math

import numpy as np
import pytest

from vortexflow import _engine
from vortexflow.env import ACTION_LEVEL_COUNT, OBS_SIZE, VortexFlowEnv


QUICK = {
    "warmup_steps": 2000,
    "warmup_average_steps": 500,
    "action_interval": 10,
    "episode_steps": 20,
    "thread_count": 2,
}


def test_same_seed_gives_identical_trajectories():
    rollouts = []
    for _ in range(2):
        env = VortexFlowEnv(3, jet_count=4, seed=5, level_count=2, **QUICK)
        observations = [env.reset().copy()]
        rng = np.random.default_rng(0)
        for _ in range(25):
            observations.append(env.step(rng.integers(0, ACTION_LEVEL_COUNT, env.agent_count))[0].copy())
        rollouts.append(np.stack(observations))
    assert rollouts[0].shape[-1] == OBS_SIZE
    assert np.isfinite(rollouts[0]).all()
    np.testing.assert_array_equal(rollouts[0], rollouts[1])


@pytest.mark.parametrize(
    "overrides",
    [
        {"env_count": 0},
        {"jet_count": 1},
        {"jet_count": _engine.MAX_JETS + 1},
        {"reynolds_min": 5.0},
        {"reynolds_min": 120.0, "reynolds_max": 80.0},
        {"reynolds_max": math.nan},
        {"warmup_steps": 100, "warmup_average_steps": 200},
        {"episode_steps": 0},
        {"thread_count": 0},
    ],
)
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        VortexFlowEnv(**{"env_count": 1, **QUICK, **overrides})


def test_out_of_range_action_is_rejected():
    env = VortexFlowEnv(1, jet_count=2, **QUICK)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.full(2, ACTION_LEVEL_COUNT))


def test_jets_have_zero_net_mass_flux():
    env = VortexFlowEnv(2, jet_count=8, **QUICK)
    env.reset()
    observations, _, _ = env.step(np.array([4, 4, 4, 0, 1, 2, 3, 4] * 2))
    jet_speeds = observations[:, _engine.OBS_JET_OFFSET + 4].reshape(2, 8)
    np.testing.assert_allclose(jet_speeds.sum(axis=1), 0.0, atol=1e-5)
    assert np.abs(jet_speeds).max() > 0.5


def test_steady_drag_matches_benchmark_at_reynolds_20():
    # Schafer and Turek 2D-1 (blockage 0.24): drag coefficient 5.58; this grid has blockage 0.25 and 12 cells per diameter
    env = VortexFlowEnv(
        1,
        jet_count=2,
        controller="zero",
        reynolds_min=20.0,
        reynolds_max=20.0,
        level_count=1,
        warmup_steps=12000,
        warmup_average_steps=2000,
        action_interval=10,
        episode_steps=20,
        thread_count=1,
    )
    assert env.levels()[0]["drag_ref"] == pytest.approx(5.58, rel=0.08)


def test_vortex_shedding_frequency_at_reynolds_100():
    env = VortexFlowEnv(
        1,
        jet_count=2,
        controller="zero",
        reynolds_min=100.0,
        reynolds_max=100.0,
        level_count=1,
        warmup_steps=30000,
        warmup_average_steps=5000,
        action_interval=10,
        episode_steps=400,
        phase_jitter_steps=0,
        thread_count=1,
    )
    env.reset()
    lift = []
    for _ in range(300):
        env.step(np.zeros(2))
        lift.append(env.velocity_field(0)["lift"])
    spectrum = np.abs(np.fft.rfft(np.array(lift) - np.mean(lift)))
    period_steps = len(lift) * 10 / spectrum.argmax()
    strouhal = _engine.CYLINDER_DIAMETER_CELLS / (_engine.MEAN_INFLOW_SPEED * period_steps)
    assert strouhal == pytest.approx(0.30, abs=0.03)
    assert np.ptp(lift) > 1.0


def test_lift_feedback_moves_jets_and_zero_control_does_not():
    env = VortexFlowEnv(1, jet_count=4, controller="zero", **QUICK)
    env.reset()
    observations, _, _ = env.step(np.zeros(4))
    assert np.abs(observations[:, _engine.OBS_JET_OFFSET + 4]).max() == 0.0
    env.set_controller("lift_feedback", -2.0)
    env.step(np.zeros(4))
    observations, _, _ = env.step(np.zeros(4))
    assert np.abs(observations[:, _engine.OBS_JET_OFFSET + 4]).max() > 0.0
