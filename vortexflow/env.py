import numpy as np

from vortexflow import _engine


OBS_SIZE = _engine.OBS_SIZE
OBS_JET_OFFSET = _engine.OBS_JET_OFFSET
ACTION_LEVEL_COUNT = _engine.ACTION_LEVEL_COUNT
GRID_NX = _engine.GRID_NX
GRID_NY = _engine.GRID_NY
CONTROLLERS = {
    "policy": _engine.CONTROLLER_POLICY,
    "zero": _engine.CONTROLLER_ZERO,
    "lift_feedback": _engine.CONTROLLER_LIFT_FEEDBACK,
}


class VortexFlowEnv:
    """Batched 2D cylinder flows; every jet on every cylinder is an agent of one shared policy."""

    def __init__(
        self,
        env_count,
        jet_count=8,
        seed=0,
        controller="policy",
        reward_conditioning=True,
        reynolds_min=80.0,
        reynolds_max=120.0,
        level_count=3,
        warmup_steps=40000,
        warmup_average_steps=10000,
        action_interval=50,
        episode_steps=80,
        phase_jitter_steps=1000,
        feedback_gain=0.0,
        thread_count=4,
    ):
        if controller not in CONTROLLERS:
            raise ValueError(f"unknown controller {controller}")
        self.env_count = env_count
        self.jet_count = jet_count
        self.agent_count = env_count * jet_count
        self.observations = np.zeros((self.agent_count, OBS_SIZE), dtype=np.float32)
        self.actions = np.zeros(self.agent_count, dtype=np.int32)
        self.rewards = np.zeros(self.agent_count, dtype=np.float32)
        self.terminals = np.zeros(self.agent_count, dtype=np.uint8)
        self._handle = _engine.create(
            env_count=env_count,
            jet_count=jet_count,
            seed=seed,
            controller=CONTROLLERS[controller],
            reward_conditioning=int(reward_conditioning),
            reynolds_min=reynolds_min,
            reynolds_max=reynolds_max,
            level_count=level_count,
            warmup_steps=warmup_steps,
            warmup_average_steps=warmup_average_steps,
            action_interval=action_interval,
            episode_steps=episode_steps,
            phase_jitter_steps=phase_jitter_steps,
            feedback_gain=feedback_gain,
            thread_count=thread_count,
            observations=self.observations,
            actions=self.actions,
            rewards=self.rewards,
            terminals=self.terminals,
        )

    def reset(self):
        _engine.reset(self._handle)
        return self.observations

    def step(self, actions):
        self.actions[:] = actions
        _engine.step(self._handle)
        return self.observations, self.rewards, self.terminals

    def set_controller(self, controller, feedback_gain=0.0):
        _engine.set_controller(self._handle, CONTROLLERS[controller], feedback_gain)

    def levels(self):
        return _engine.levels(self._handle)

    def velocity_field(self, env_idx):
        field = _engine.velocity_field(self._handle, env_idx)
        shape = (GRID_NY, GRID_NX)
        field["ux"] = np.frombuffer(field["ux"], dtype=np.float32).reshape(shape)
        field["uy"] = np.frombuffer(field["uy"], dtype=np.float32).reshape(shape)
        field["cell_type"] = np.frombuffer(field["cell_type"], dtype=np.uint8).reshape(shape)
        return field

    def pop_log(self):
        return _engine.pop_log(self._handle)


def summarize_log(log):
    """Drag reduction is relative to each flow's own uncontrolled mean drag."""
    steps = max(log["action_steps"], 1e-9)
    return {
        "drag_coefficient": log["drag_sum"] / steps,
        "uncontrolled_drag_coefficient": log["drag_ref_sum"] / steps,
        "drag_reduction_percent": 100.0 * (1.0 - log["drag_sum"] / max(log["drag_ref_sum"], 1e-9)),
        "mean_abs_lift_coefficient": log["abs_lift_sum"] / steps,
        "mean_jet_speed_fraction": log["actuation_sum"] / steps,
        "mean_episode_return": log["return_sum"] / max(log["episodes"], 1e-9),
        "divergences_per_episode": log["divergences"] / max(log["episodes"], 1e-9),
        "action_steps": log["action_steps"],
    }
