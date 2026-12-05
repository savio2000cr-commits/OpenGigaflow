"""Coefficient-binned crash attribution and the reward-range ablation wiring."""

import os
import subprocess

import numpy as np
import pytest
import yaml

from opengigaflow.ocean.drive import binding
from opengigaflow.ocean.drive.drive import Drive
from opengigaflow.ocean.evaluation_utils.crash_attribution import (
    AGENT_I32_ACTIVE_IDX,
    NO_PARTNER_IDX,
    CrashEventTracker,
    attribute_collisions,
    attribute_offroad,
)
from opengigaflow.rl import load_config


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ABLATION_SCRIPT = os.path.join(REPO_ROOT, "scripts", "ablation", "reward_range_ablation.sh")
COLLISION_IDX = binding.REWARD_COEF_COLLISION
OFFROAD_IDX = binding.REWARD_COEF_OFFROAD
AGENT_CAPACITY = 4
ARM_RANGES = {"baseline": (0.0, 3.0), "narrowed": (1.0, 3.0)}


def _frame(partner_idx, collision_coefs, offroad=(0, 0, 0, 0), active=(1, 1, 1, 0)):
    agent_i32 = np.zeros((1, AGENT_CAPACITY, binding.AGENT_I32_FIELDS), dtype=np.int32)
    agent_i32[0, :, AGENT_I32_ACTIVE_IDX] = active
    agent_i32[0, :, binding.AGENT_I32_COLLISION_PARTNER_IDX] = partner_idx
    metrics = np.zeros((1, AGENT_CAPACITY, binding.METRICS_F32_FIELDS), dtype=np.float32)
    metrics[0, :, binding.METRIC_OFFROAD_IDX] = offroad
    coefs = np.zeros((1, AGENT_CAPACITY, binding.NUM_REWARD_COEFS), dtype=np.float32)
    coefs[0, :, COLLISION_IDX] = collision_coefs
    coefs[0, :, OFFROAD_IDX] = collision_coefs
    return agent_i32, metrics, coefs


def test_mutual_collision_recorded_once_and_non_policy_partner_counted():
    tracker = CrashEventTracker(1, AGENT_CAPACITY)
    collision_coefs = (0.05, 2.0, 0.3, 0.0)
    tracker.observe_frame(*_frame((NO_PARTNER_IDX,) * 4, collision_coefs))
    tracker.observe_frame(*_frame((1, 0, 3, NO_PARTNER_IDX), collision_coefs))
    tracker.observe_frame(*_frame((1, 0, 3, NO_PARTNER_IDX), collision_coefs))
    assert len(tracker.pair_coefs) == 1
    assert tracker.non_policy_partner_count == 1

    report = attribute_collisions(tracker, COLLISION_IDX, thresholds=(0.1, 3.0))
    assert report["collision_pair_count"] == 1
    below_tenth, below_three = report["bins"]
    assert below_tenth["collision_share_any_below"] == 1.0
    assert below_tenth["collision_share_both_below"] == 0.0
    assert below_three["collision_share_both_below"] == 1.0
    assert below_tenth["random_pair_share_any_below"] == pytest.approx(1.0 - (2.0 / 3.0) ** 2)


def test_partner_seen_first_is_not_recorded_again():
    tracker = CrashEventTracker(1, AGENT_CAPACITY)
    collision_coefs = (0.05, 2.0, 0.3, 0.0)
    tracker.observe_frame(*_frame((1, NO_PARTNER_IDX, NO_PARTNER_IDX, NO_PARTNER_IDX), collision_coefs))
    tracker.observe_frame(*_frame((1, 0, NO_PARTNER_IDX, NO_PARTNER_IDX), collision_coefs))
    assert len(tracker.pair_coefs) == 1


def test_offroad_entries_counted_on_rising_edge():
    tracker = CrashEventTracker(1, AGENT_CAPACITY)
    coefs = (0.05, 2.0, 0.3, 0.0)
    no_partner = (NO_PARTNER_IDX,) * 4
    tracker.observe_frame(*_frame(no_partner, coefs, offroad=(1, 0, 0, 1)))
    tracker.observe_frame(*_frame(no_partner, coefs, offroad=(1, 1, 0, 1)))
    report = attribute_offroad(tracker, OFFROAD_IDX, thresholds=(0.1,))
    assert report["offroad_event_count"] == 2
    assert report["bins"][0]["offroad_share_below"] == 0.5
    assert report["bins"][0]["population_share_below"] == pytest.approx(1.0 / 3.0)


def test_frame_export_reports_valid_collision_partners():
    env_kwargs = dict(load_config("opengigaflow", overrides=[])["env"])
    env_kwargs.update(num_agents=64, min_agents_per_env=1, max_agents_per_env=64, num_maps=2, seed=3)
    env = Drive(**env_kwargs)
    env.reset(seed=3)
    agent_capacity = max(len(scenario["agents"] or []) for scenario in env.get_state())
    traffic_capacity = max(max(len(scenario["traffic_elements"] or []) for scenario in env.get_state()), 1)
    field_counts = (
        binding.AGENT_F32_FIELDS,
        binding.AGENT_I32_FIELDS,
        binding.METRICS_F32_FIELDS,
        binding.TRAFFIC_I16_FIELDS,
        env.num_goals * binding.GOAL_XY_FIELDS,
        binding.REWARD_F32_FIELDS,
        binding.NUM_REWARD_COEFS,
    )
    dtypes = (np.float32, np.int32, np.float32, np.int16, np.float32, np.float32, np.float32)
    frames = [
        np.zeros((env.num_envs, traffic_capacity if field_idx == 3 else agent_capacity, fields), dtype)
        for field_idx, (fields, dtype) in enumerate(zip(field_counts, dtypes))
    ]
    tracker = CrashEventTracker(env.num_envs, agent_capacity)
    action_rng = np.random.default_rng(3)
    for _ in range(120):
        env.step(action_rng.uniform(-1.0, 1.0, size=env.actions.shape).astype(env.actions.dtype))
        env.get_obs_html_frame(*frames)
        partner_idx = frames[1][..., binding.AGENT_I32_COLLISION_PARTNER_IDX]
        assert np.all((partner_idx >= NO_PARTNER_IDX) & (partner_idx < agent_capacity))
        tracker.observe_frame(frames[1], frames[2], frames[6])

    frames[1] = np.zeros((env.num_envs, agent_capacity, binding.AGENT_I32_FIELDS - 1), dtype=np.int32)
    with pytest.raises(ValueError, match="AGENT_I32_FIELDS"):
        env.get_obs_html_frame(*frames)
    env.close()
    assert tracker.pair_coefs, "random actions over 120 steps should produce at least one policy-policy collision"
    for first, second in tracker.pair_coefs:
        assert 0.0 <= first[COLLISION_IDX] <= 3.0 and 0.0 <= second[COLLISION_IDX] <= 3.0


def test_selfplay_fast_vector_inside_every_arm_range():
    benchmark_path = os.path.join(REPO_ROOT, "opengigaflow", "config", "evaluation", "benchmark.yaml")
    benchmark_config = yaml.safe_load(open(benchmark_path))
    selfplay_fast = next(entry for entry in benchmark_config["benchmarks"] if entry["name"] == "selfplay_fast")
    eval_env = {**benchmark_config["env"], **selfplay_fast["env"]}
    assert eval_env["reward_randomization"] is False
    for range_min, range_max in ARM_RANGES.values():
        assert range_min <= eval_env["reward_collision"] <= range_max
        assert range_min <= eval_env["reward_offroad"] <= range_max


def test_ablation_script_dry_run_matches_seeds_and_steps():
    environment = {**os.environ, "DRY_RUN": "1", "TOTAL_TIMESTEPS": "12345", "SEEDS": "7 8"}
    output = subprocess.run(
        ["bash", ABLATION_SCRIPT], cwd=REPO_ROOT, env=environment, capture_output=True, text=True, check=True
    ).stdout
    train_lines = [line for line in output.splitlines() if " train " in line]
    assert len(train_lines) == 6
    assert all("train.total_timesteps=12345" in line for line in train_lines)
    assert sum("reward_randomization_ranges.collision=[1.0,3.0]" in line for line in train_lines) == 2
    assert sum("reward_randomization_ranges.offroad=[1.0,3.0]" in line for line in train_lines) == 2
    assert sum("eval selfplay_fast" in line for line in output.splitlines()) == 6
    assert sum("crash_attribution.py" in line for line in output.splitlines()) == 6


def test_ablation_script_requires_steps():
    environment = {key: value for key, value in os.environ.items() if key != "TOTAL_TIMESTEPS"}
    result = subprocess.run(["bash", ABLATION_SCRIPT], cwd=REPO_ROOT, env=environment, capture_output=True)
    assert result.returncode != 0
