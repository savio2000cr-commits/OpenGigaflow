"""Reward-conditioned checkpoints refuse a coefficient observation mapping other than the one they trained on."""

import copy
import os

import pytest

import opengigaflow
from opengigaflow.ocean.cosim import arch
from opengigaflow.ocean.drive import binding
from opengigaflow.rl import load_config, train


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V1_RUN_DIR = os.path.join(REPO_ROOT, "weights", "opengigaflow_v_1_0_0_seed_1000")
V1_SPEED_SCALE = 2.0


def _v1_config():
    return arch.load_checkpoint_config(os.path.join(V1_RUN_DIR, "config.yaml"))


def _saved_config(speed_scale=V1_SPEED_SCALE):
    return {
        "env": {"reward_conditioning": True, "conditioning_speed_scale": speed_scale},
        arch.REWARD_OBS_NORMALIZATION_KEY: arch.reward_obs_normalization(speed_scale),
    }


def test_v1_table_matches_this_build():
    assert tuple(binding.REWARD_BOUNDS_MIN) == pytest.approx(arch.V1_0_0_REWARD_BOUNDS_MIN, rel=1e-6)
    assert tuple(binding.REWARD_BOUNDS_MAX) == pytest.approx(arch.V1_0_0_REWARD_BOUNDS_MAX, rel=1e-6)


def test_legacy_v1_checkpoint_accepted_at_its_speed_scale():
    arch.verify_reward_obs_normalization(_v1_config(), V1_SPEED_SCALE)


def test_legacy_v1_checkpoint_rejects_other_speed_scale():
    with pytest.raises(ValueError, match="conditioning_speed_scale=2.0"):
        arch.verify_reward_obs_normalization(_v1_config(), 1.5)


def test_legacy_checkpoint_without_speed_scale_rejected():
    legacy_config = {"env": {"reward_conditioning": True}}
    with pytest.raises(ValueError, match="mapping is unknown"):
        arch.verify_reward_obs_normalization(legacy_config, V1_SPEED_SCALE)


def test_saved_record_round_trips():
    arch.verify_reward_obs_normalization(_saved_config(), V1_SPEED_SCALE)


@pytest.mark.parametrize("key", ["bounds_min", "bounds_max"])
def test_saved_bounds_mismatch_rejected(key):
    checkpoint_config = _saved_config()
    checkpoint_config[arch.REWARD_OBS_NORMALIZATION_KEY][key][binding.REWARD_COEF_COLLISION] += 1.0
    with pytest.raises(ValueError, match=rf"{key}\[{binding.REWARD_COEF_COLLISION}\]"):
        arch.verify_reward_obs_normalization(checkpoint_config, V1_SPEED_SCALE)


def test_saved_bounds_wrong_length_rejected():
    checkpoint_config = _saved_config()
    checkpoint_config[arch.REWARD_OBS_NORMALIZATION_KEY]["bounds_min"].pop()
    with pytest.raises(ValueError, match="coefficients"):
        arch.verify_reward_obs_normalization(checkpoint_config, V1_SPEED_SCALE)


def test_saved_speed_scale_mismatch_rejected():
    with pytest.raises(ValueError, match="conditioning_speed_scale"):
        arch.verify_reward_obs_normalization(_saved_config(speed_scale=1.5), V1_SPEED_SCALE)


def test_unconditioned_checkpoint_skipped():
    arch.verify_reward_obs_normalization({"env": {"reward_conditioning": False}}, 1.5)


def test_cosim_kwargs_reject_mismatch():
    checkpoint_config = _saved_config()
    checkpoint_config["env"]["conditioning_speed_scale"] = 1.5
    with pytest.raises(ValueError, match="conditioning_speed_scale"):
        arch.shadow_env_kwargs(checkpoint_config)


def test_fine_tune_rejects_mismatch_before_building_envs():
    args = load_config("opengigaflow", overrides=["env.conditioning_speed_scale=1.5"])
    args["load_model_path"] = os.path.join(V1_RUN_DIR, "final_model.pt")
    with pytest.raises(opengigaflow.APIUsageError, match="Cannot fine-tune"):
        train("opengigaflow", args=copy.deepcopy(args))
