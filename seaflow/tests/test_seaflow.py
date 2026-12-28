import csv
import datetime
import math

import numpy as np
import pytest

from seaflow import _engine
from seaflow.ais import KNOTS_TO_MPS, build_scenario, validate_scenario
from seaflow.env import ACTION_COUNT, OBS_SIZE, SeaFlowEnv, summarize_log


def two_ship_scenario(other_x_m, other_y_m, other_heading_rad, step_count=120):
    """Ego starts at (2000, 4000) heading east at 6 m/s; the other ship replays a straight track."""
    speed_mps = 6.0
    time_s = np.arange(step_count) * 5.0
    ego_x_m = 2000.0 + speed_mps * time_s
    other_track_x_m = other_x_m + speed_mps * np.cos(other_heading_rad) * time_s
    other_track_y_m = other_y_m + speed_mps * np.sin(other_heading_rad) * time_s
    return {
        "x_m": np.stack([ego_x_m, other_track_x_m]),
        "y_m": np.stack([np.full(step_count, 4000.0), other_track_y_m]),
        "heading_rad": np.stack([np.zeros(step_count), np.full(step_count, other_heading_rad)]),
        "speed_mps": np.full((2, step_count), speed_mps),
        "valid": np.ones((2, step_count), dtype=np.uint8),
        "length_m": np.array([150.0, 150.0]),
        "ego_idx": 0,
        "world_size_m": 8000.0,
        "dt_s": 5.0,
    }


def first_ego_role(scenario):
    env = SeaFlowEnv(1, 2, seed=0, mode="replay", ego_controller="straight", reward_conditioning=False)
    env.set_replay(0, scenario)
    env.reset()
    for _ in range(scenario["valid"].shape[1] - 1):
        env.step(np.zeros(2))
        role = env.env_state(0)["ships"][0]["roles"][1] & 0x7F
        if role:
            return role
    return 0


def test_same_seed_gives_identical_trajectories():
    rollouts = []
    for _ in range(2):
        env = SeaFlowEnv(4, 12, seed=3)
        observations = [env.reset().copy()]
        rng = np.random.default_rng(0)
        for _ in range(200):
            observations.append(env.step(rng.integers(0, ACTION_COUNT, env.agent_count))[0].copy())
        rollouts.append(np.stack(observations))
    assert rollouts[0].shape[-1] == OBS_SIZE
    np.testing.assert_array_equal(rollouts[0], rollouts[1])


def test_observations_are_finite_and_bounded():
    env = SeaFlowEnv(4, 24, seed=1)
    env.reset()
    for _ in range(300):
        observations, rewards, _ = env.step(np.random.default_rng(1).integers(0, ACTION_COUNT, env.agent_count))
        assert np.isfinite(observations).all() and np.isfinite(rewards).all()
    assert np.abs(observations).max() < 50.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"env_count": 0},
        {"ships_per_env": _engine.MAX_SHIPS_PER_ENV + 1},
        {"world_size_m": -1.0},
        {"world_size_m": math.nan},
        {"scenario_steps": 0},
        {"encounter_spawn_probability": 1.5},
        {"max_islands": 99},
    ],
)
def test_invalid_config_is_rejected(overrides):
    config = {"env_count": 2, "ships_per_env": 8, "seed": 0, **overrides}
    with pytest.raises(ValueError):
        SeaFlowEnv(**config)


def test_out_of_range_action_is_rejected():
    env = SeaFlowEnv(1, 4, seed=0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.full(4, ACTION_COUNT))


def test_replay_validation_rejects_bad_scenarios():
    env = SeaFlowEnv(1, 2, seed=0, mode="replay", ego_controller="straight")
    with pytest.raises(RuntimeError):
        env.reset()
    nan_scenario = two_ship_scenario(4000.0, 4000.0, math.pi)
    nan_scenario["x_m"][1, 5] = math.nan
    missing_ego = two_ship_scenario(4000.0, 4000.0, math.pi)
    missing_ego["valid"][0, 0] = 0
    outside_world = two_ship_scenario(4000.0, 4000.0, math.pi)
    outside_world["y_m"][1, :] = 9000.0
    for scenario in (nan_scenario, missing_ego, outside_world):
        with pytest.raises(ValueError):
            env.set_replay(0, scenario)
        with pytest.raises(ValueError):
            validate_scenario({key: np.asarray(value) for key, value in scenario.items()})


def test_encounter_classification_follows_colregs():
    head_on = two_ship_scenario(5000.0, 4000.0, math.pi)
    crossing_from_starboard = two_ship_scenario(3500.0, 2500.0, math.pi / 2)
    crossing_from_port = two_ship_scenario(3500.0, 5500.0, -math.pi / 2)
    assert first_ego_role(head_on) == _engine.ROLE_HEAD_ON
    assert first_ego_role(crossing_from_starboard) == _engine.ROLE_GIVE_WAY
    assert first_ego_role(crossing_from_port) == _engine.ROLE_STAND_ON


def test_rule_based_baseline_collides_less_than_straight():
    rates = {}
    for controller in ("straight", "rule_based"):
        env = SeaFlowEnv(
            8, 16, seed=5, ego_controller=controller, other_controller=controller, reward_conditioning=False
        )
        env.reset()
        for _ in range(720):
            env.step(np.zeros(env.agent_count))
        rates[controller] = summarize_log(env.pop_log())["collisions_per_ship_hour"]
    assert rates["rule_based"] < 0.5 * rates["straight"]


def test_sbmpc_baseline_is_safer_than_straight_and_reaches_more_goals_than_rule_based():
    summaries = {}
    for controller in ("straight", "rule_based", "sbmpc"):
        env = SeaFlowEnv(
            8, 16, seed=5, ego_controller=controller, other_controller=controller, reward_conditioning=False
        )
        env.reset()
        for _ in range(720):
            env.step(np.zeros(env.agent_count))
        summaries[controller] = summarize_log(env.pop_log())
    assert summaries["sbmpc"]["collisions_per_ship_hour"] < 0.5 * summaries["straight"]["collisions_per_ship_hour"]
    assert summaries["sbmpc"]["goals_per_ship_hour"] > 2.0 * summaries["rule_based"]["goals_per_ship_hour"]


def test_sbmpc_gives_way_to_starboard_in_a_head_on_encounter():
    scenario = two_ship_scenario(5000.0, 4000.0, math.pi)
    env = SeaFlowEnv(1, 2, seed=0, mode="replay", ego_controller="sbmpc", world_size_m=16000.0)
    env.set_replay(0, scenario)
    env.reset()
    min_lateral_m = 0.0
    for _ in range(60):
        env.step(np.zeros(env.agent_count))
        ego = env.env_state(0)["ships"][scenario["ego_idx"]]
        min_lateral_m = min(min_lateral_m, ego["y_m"] - 4000.0)
    assert min_lateral_m < -100.0


def test_log_is_split_by_controller():
    env = SeaFlowEnv(4, 8, seed=2, ego_controller="straight", other_controller="rule_based")
    env.reset()
    for _ in range(72):
        env.step(np.zeros(env.agent_count))
    logs = env.pop_logs_by_controller()
    assert logs["straight"]["ship_hours"] == pytest.approx(4 * 72 * 5.0 / 3600.0, rel=1e-4)
    assert logs["rule_based"]["ship_hours"] == pytest.approx(7 * logs["straight"]["ship_hours"], rel=1e-4)
    assert logs["policy"]["ship_hours"] == 0.0


def test_ais_csv_round_trip(tmp_path):
    csv_path = tmp_path / "ais.csv"
    start_time = datetime.datetime(2024, 1, 1, 12, 0, 0)
    center_lat, center_lon = 37.8, -122.5
    vessels = [(111, -2000.0, 0.0, 90.0, 12.0), (222, 0.0, -2000.0, 0.0, 10.0)]
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading", "Length"])
        for mmsi, east_m, north_m, cog_deg, sog_knots in vessels:
            for time_s in range(-60, 1300, 10):
                distance_m = sog_knots * KNOTS_TO_MPS * time_s
                x_m = east_m + distance_m * math.sin(math.radians(cog_deg))
                y_m = north_m + distance_m * math.cos(math.radians(cog_deg))
                lat = center_lat + math.degrees(y_m / 6_371_000.0)
                lon = center_lon + math.degrees(x_m / (6_371_000.0 * math.cos(math.radians(center_lat))))
                timestamp = (start_time + datetime.timedelta(seconds=time_s)).isoformat()
                writer.writerow([mmsi, timestamp, lat, lon, sog_knots, cog_deg, cog_deg, 100])
        writer.writerow([333, "not-a-time", "x", "y", 1, 2, 3, 4])
    scenario = build_scenario(csv_path, start_time, 1200, center_lat, center_lon, 16000.0)
    assert scenario["valid"].shape == (2, 241) and scenario["valid"].all()
    np.testing.assert_allclose(scenario["x_m"][0, 0], 6000.0, atol=1.0)
    np.testing.assert_allclose(scenario["heading_rad"][0], 0.0, atol=1e-4)
    np.testing.assert_allclose(scenario["heading_rad"][1], math.pi / 2, atol=1e-4)
    np.testing.assert_allclose(scenario["speed_mps"][0], 12.0 * KNOTS_TO_MPS, rtol=1e-4)
    env = SeaFlowEnv(1, 2, seed=0, mode="replay", ego_controller="rule_based", world_size_m=16000.0)
    env.set_replay(0, scenario)
    env.reset()
    for _ in range(240):
        env.step(np.zeros(2))
    assert env.pop_log("rule_based")["ship_episodes"] == 1.0


def test_sbmpc_exposes_expert_actions_in_the_policy_action_space():
    env = SeaFlowEnv(2, 12, seed=4, ego_controller="sbmpc", other_controller="sbmpc")
    env.reset()
    seen = set()
    for _ in range(200):
        env.step(np.zeros(env.agent_count))
        assert env.expert_actions.min() >= 0 and env.expert_actions.max() < ACTION_COUNT
        seen.update(env.expert_actions.tolist())
    assert len(seen) > ACTION_COUNT // 2
