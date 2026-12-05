"""env.reward_randomization_ranges narrows per-coefficient sampling without touching the obs normalization."""

import math

import numpy as np
import pytest

import opengigaflow
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.ocean.drive import binding
from opengigaflow.ocean.drive.drive import Drive, UNIFORM_REWARD_COEF_IDX, reward_sampling_ranges_from_overrides
from opengigaflow.rl import load_config


AGENT_COUNT = 64
STEP_COUNT = 40
SEED = 11
COLLISION_RANGE = [1.0, 3.0]


def _env_kwargs(overrides=()):
    env_kwargs = dict(load_config("opengigaflow", overrides=list(overrides))["env"])
    env_kwargs.update(
        num_agents=AGENT_COUNT, min_agents_per_env=1, max_agents_per_env=AGENT_COUNT, num_maps=2, seed=SEED
    )
    return env_kwargs


def _rollout(env_kwargs):
    env = Drive(**env_kwargs)
    obs, _ = env.reset(seed=SEED)
    action_rng = np.random.default_rng(SEED)
    observations, rewards = [obs.copy()], []
    for _ in range(STEP_COUNT):
        actions = action_rng.uniform(-1.0, 1.0, size=env.actions.shape).astype(env.actions.dtype)
        obs, reward, _, _, _ = env.step(actions)
        observations.append(obs.copy())
        rewards.append(reward.copy())
    coef_obs = np.stack(observations)[..., env.ego_features : env.ego_features + env.num_reward_coefs]
    env.close()
    return np.stack(observations), np.stack(rewards), coef_obs


def _denormalized(coef_obs, coef_idx):
    bound_min, bound_max = binding.REWARD_BOUNDS_MIN[coef_idx], binding.REWARD_BOUNDS_MAX[coef_idx]
    return bound_min + (coef_obs[..., coef_idx] + 1.0) * 0.5 * (bound_max - bound_min)


def test_explicit_default_ranges_match_no_override():
    default_obs, default_rewards, _ = _rollout(_env_kwargs())
    explicit_ranges = {
        name: [binding.REWARD_BOUNDS_MIN[idx], binding.REWARD_BOUNDS_MAX[idx]]
        for name, idx in UNIFORM_REWARD_COEF_IDX.items()
    }
    explicit_kwargs = _env_kwargs()
    explicit_kwargs["reward_randomization_ranges"] = explicit_ranges
    explicit_obs, explicit_rewards, _ = _rollout(explicit_kwargs)
    np.testing.assert_array_equal(default_obs, explicit_obs)
    np.testing.assert_array_equal(default_rewards, explicit_rewards)


def test_override_changes_only_that_coefficient():
    _, _, default_coef_obs = _rollout(_env_kwargs())
    override = f"+env.reward_randomization_ranges.collision=[{COLLISION_RANGE[0]},{COLLISION_RANGE[1]}]"
    _, _, override_coef_obs = _rollout(_env_kwargs([override]))

    collision_idx = binding.REWARD_COEF_COLLISION
    collision = _denormalized(override_coef_obs, collision_idx)
    assert collision.min() >= COLLISION_RANGE[0] - 1e-5
    assert collision.max() <= COLLISION_RANGE[1] + 1e-5
    assert _denormalized(default_coef_obs, collision_idx).min() < COLLISION_RANGE[0]

    other_coefs = [idx for idx in range(binding.NUM_REWARD_COEFS) if idx != collision_idx]
    np.testing.assert_array_equal(default_coef_obs[..., other_coefs], override_coef_obs[..., other_coefs])


@pytest.mark.parametrize(
    "range_overrides,message",
    [
        ({"colision": [1.0, 3.0]}, "unknown coefficient"),
        ({"goal_speed": [1.0, 3.0]}, "pinned"),
        ({"velocity": [0.0, 1e-3]}, "pinned"),
        ({"timestep": [0.0, 1e-5]}, "pinned"),
        ({"throttle": [0.9, 1.1]}, "mixed-uniform"),
        ({"speed": [0.9, 1.1]}, "conditioning_speed_scale"),
        ({"collision": 2.0}, r"\[min, max\] pair"),
        ({"collision": [1.0, 2.0, 3.0]}, r"\[min, max\] pair"),
        ({"collision": ["1", "3"]}, r"\[min, max\] pair"),
        ({"collision": [math.nan, 3.0]}, "finite"),
        ({"collision": [1.0, math.inf]}, "finite"),
        ({"collision": [3.0, 1.0]}, "min <= max"),
        ({"collision": [-1.0, 3.0]}, "normalization bounds"),
        ({"lane_align": [2.4e-4, 1e-2]}, "normalization bounds"),
        ([["collision", 1.0, 3.0]], "mapping"),
    ],
)
def test_invalid_ranges_raise(range_overrides, message):
    with pytest.raises(ValueError, match=message):
        reward_sampling_ranges_from_overrides(range_overrides)


def test_float32_bound_endpoints_accepted():
    ranges = reward_sampling_ranges_from_overrides({"lane_align": [2.5e-4, 2.5e-2]})
    lane_align_idx = binding.REWARD_COEF_LANE_ALIGN
    assert ranges[2 * lane_align_idx : 2 * lane_align_idx + 2] == [2.5e-4, 2.5e-2]


def test_override_validated_but_unused_without_randomization():
    override = "+env.reward_randomization_ranges.collision=[1.0,3.0]"
    plain_kwargs = _env_kwargs(["env.reward_randomization=false"])
    _, _, plain_coef_obs = _rollout(plain_kwargs)
    _, _, override_coef_obs = _rollout(_env_kwargs(["env.reward_randomization=false", override]))
    np.testing.assert_array_equal(plain_coef_obs, override_coef_obs)


def test_config_validation_rejects_invalid_range():
    args = load_config("opengigaflow", overrides=["+env.reward_randomization_ranges.collision=[3.0,1.0]"])
    with pytest.raises(opengigaflow.APIUsageError, match="env.reward_randomization_ranges"):
        validate_opengigaflow_config(args, "training")
