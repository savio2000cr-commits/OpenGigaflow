import numpy as np

from seaflow import _engine


OBS_SIZE = _engine.OBS_SIZE
EGO_FEATURE_COUNT = _engine.EGO_FEATURE_COUNT
PARTNER_SLOT_COUNT = _engine.PARTNER_SLOT_COUNT
PARTNER_FEATURE_COUNT = _engine.PARTNER_FEATURE_COUNT
ISLAND_SLOT_COUNT = _engine.ISLAND_SLOT_COUNT
ISLAND_FEATURE_COUNT = _engine.ISLAND_FEATURE_COUNT
ACTION_COUNT = _engine.ACTION_COUNT
MAX_SHIPS_PER_ENV = _engine.MAX_SHIPS_PER_ENV
DT_SECONDS = _engine.DT_SECONDS
MODES = {"selfplay": _engine.MODE_SELFPLAY, "replay": _engine.MODE_REPLAY}
CONTROLLERS = {
    "policy": _engine.CONTROLLER_POLICY,
    "straight": _engine.CONTROLLER_STRAIGHT,
    "rule_based": _engine.CONTROLLER_RULE_BASED,
    "sbmpc": _engine.CONTROLLER_SBMPC,
}


class SeaFlowEnv:
    """Batched multi-ship COLREGs env: every policy-controlled ship is an agent of one shared policy."""

    def __init__(
        self,
        env_count,
        ships_per_env,
        seed,
        mode="selfplay",
        ego_controller="policy",
        other_controller="policy",
        reward_conditioning=True,
        max_islands=4,
        scenario_steps=720,
        world_size_m=8000.0,
        encounter_spawn_probability=0.5,
    ):
        if mode not in MODES or ego_controller not in CONTROLLERS or other_controller not in CONTROLLERS:
            raise ValueError(f"unknown mode/controller: {mode}, {ego_controller}, {other_controller}")
        self.env_count = env_count
        self.ships_per_env = ships_per_env
        self.agent_count = env_count * ships_per_env
        self.observations = np.zeros((self.agent_count, OBS_SIZE), dtype=np.float32)
        self.actions = np.zeros(self.agent_count, dtype=np.int32)
        self.rewards = np.zeros(self.agent_count, dtype=np.float32)
        self.terminals = np.zeros(self.agent_count, dtype=np.uint8)
        self.expert_actions = np.zeros(self.agent_count, dtype=np.int32)
        self._handle = _engine.create(
            env_count=env_count,
            ships_per_env=ships_per_env,
            seed=seed,
            mode=MODES[mode],
            ego_controller=CONTROLLERS[ego_controller],
            other_controller=CONTROLLERS[other_controller],
            reward_conditioning=int(reward_conditioning),
            max_islands=max_islands,
            scenario_steps=scenario_steps,
            world_size_m=world_size_m,
            encounter_spawn_probability=encounter_spawn_probability,
            observations=self.observations,
            actions=self.actions,
            rewards=self.rewards,
            terminals=self.terminals,
            expert_actions=self.expert_actions,
        )

    def reset(self):
        _engine.reset(self._handle)
        return self.observations

    def step(self, actions):
        self.actions[:] = actions
        _engine.step(self._handle)
        return self.observations, self.rewards, self.terminals

    def set_replay(self, env_idx, scenario):
        """scenario: dict of x_m, y_m, heading_rad, speed_mps [ships, steps], valid (bool), length_m [ships], ego_idx."""
        arrays = [
            np.ascontiguousarray(scenario[key], dtype=np.float32) for key in ("x_m", "y_m", "heading_rad", "speed_mps")
        ]
        valid = np.ascontiguousarray(scenario["valid"], dtype=np.uint8)
        length_m = np.ascontiguousarray(scenario["length_m"], dtype=np.float32)
        ship_count, step_count = valid.shape
        if any(array.shape != valid.shape for array in arrays) or length_m.shape != (ship_count,):
            raise ValueError("replay arrays must share shape [ships, steps] and length_m must be [ships]")
        _engine.set_replay(
            self._handle,
            env_idx,
            ship_count,
            step_count,
            int(scenario["ego_idx"]),
            *[array.tobytes() for array in arrays],
            valid.tobytes(),
            length_m.tobytes(),
        )

    def env_state(self, env_idx):
        return _engine.env_state(self._handle, env_idx)

    def pop_log(self, controller=None):
        """Episode statistics since the last call, summed over all ships or only those run by one controller."""
        logs = _engine.pop_log(self._handle)
        if controller is not None:
            return logs[CONTROLLERS[controller]]
        return {key: sum(log[key] for log in logs) for key in logs[0]}

    def pop_logs_by_controller(self):
        logs = _engine.pop_log(self._handle)
        return {name: logs[index] for name, index in CONTROLLERS.items()}


def summarize_log(log):
    """Per-ship-hour and per-encounter rates from a raw pop_log dict."""
    hours = max(log["ship_hours"], 1e-9)
    encounters = max(log["encounters"], 1e-9)
    return {
        "collisions_per_ship_hour": log["collisions"] / hours,
        "groundings_per_ship_hour": log["groundings"] / hours,
        "offmap_per_ship_hour": log["offmaps"] / hours,
        "near_miss_minutes_per_ship_hour": log["near_miss_steps"] * DT_SECONDS / 60.0 / hours,
        "goals_per_ship_hour": log["goals"] / hours,
        "encounters_per_ship_hour": log["encounters"] / hours,
        "violated_encounter_fraction": log["encounters_violated"] / encounters,
        "crossing_ahead_per_encounter": log["crossing_ahead_events"] / encounters,
        "ship_hours": log["ship_hours"],
    }
