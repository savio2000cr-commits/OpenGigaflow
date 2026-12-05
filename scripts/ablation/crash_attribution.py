"""Roll a checkpoint out in a reward-randomized population and attribute its collisions by coefficient bin."""

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
import opengigaflow.pytorch  # noqa: E402
from opengigaflow.ocean import torch as drive_torch  # noqa: E402
from opengigaflow.ocean.cosim import arch  # noqa: E402
from opengigaflow.ocean.drive import binding  # noqa: E402
from opengigaflow.ocean.drive.drive import Drive, UNIFORM_REWARD_COEF_IDX  # noqa: E402
from opengigaflow.ocean.evaluation_utils.crash_attribution import (  # noqa: E402
    DEFAULT_COEF_THRESHOLDS,
    CrashEventTracker,
    attribute_collisions,
    attribute_offroad,
)
from opengigaflow.rl import load_config  # noqa: E402


def parse_range(text):
    coef_name, _, bounds = text.partition("=")
    range_min, range_max = (float(value) for value in bounds.split(","))
    return coef_name, [range_min, range_max]


def build_env_kwargs(checkpoint_config, cli_args):
    env_kwargs = dict(load_config("opengigaflow", overrides=[])["env"])
    accepted_keys = set(inspect.signature(Drive.__init__).parameters)
    env_kwargs.update({key: value for key, value in checkpoint_config["env"].items() if key in accepted_keys})
    env_kwargs.update(
        reward_randomization=True,
        reward_randomization_ranges=dict(cli_args.population_range),
        num_agents=cli_args.num_agents,
        min_agents_per_env=1,
        max_agents_per_env=cli_args.max_agents_per_env,
        map_dir=cli_args.map_dir,
        num_maps=cli_args.num_maps,
        seed=cli_args.seed,
        eval_mode=0,
        eval_training_render=0,
    )
    return env_kwargs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="model .pt with its run's config.yaml beside or above it")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-agents", type=int, default=256)
    parser.add_argument("--max-agents-per-env", type=int, default=50)
    parser.add_argument("--map-dir", default="opengigaflow/resources/carla")
    parser.add_argument("--num-maps", type=int, default=8)
    parser.add_argument(
        "--population-range",
        type=parse_range,
        action="append",
        default=[],
        help="coef=min,max sampling range of the evaluated population (default REWARD_BOUNDS), repeatable",
    )
    parser.add_argument("--output", help="write the attribution JSON here as well as to stdout")
    cli_args = parser.parse_args()

    checkpoint_config = arch.load_checkpoint_config(arch.checkpoint_config_path(cli_args.checkpoint))
    if not checkpoint_config["env"].get("reward_conditioning"):
        raise SystemExit("crash attribution needs a reward-conditioned checkpoint")
    env_kwargs = build_env_kwargs(checkpoint_config, cli_args)
    arch.verify_reward_obs_normalization(checkpoint_config, env_kwargs["conditioning_speed_scale"])

    torch.manual_seed(cli_args.seed)
    env = Drive(**env_kwargs)
    policy_cls = getattr(drive_torch, checkpoint_config["policy_name"])
    policy = policy_cls(env, **checkpoint_config["policy"])
    checkpoint = torch.load(cli_args.checkpoint, map_location="cpu")
    policy = opengigaflow.pytorch.load_policy_weights(policy, checkpoint).eval()

    obs, _ = env.reset(seed=cli_args.seed)
    frame_arrays = {
        "agent_f32": (binding.AGENT_F32_FIELDS, np.float32),
        "agent_i32": (binding.AGENT_I32_FIELDS, np.int32),
        "metrics_f32": (binding.METRICS_F32_FIELDS, np.float32),
        "traffic_i16": (binding.TRAFFIC_I16_FIELDS, np.int16),
        "goals_f32": (env.num_goals * binding.GOAL_XY_FIELDS, np.float32),
        "rewards_f32": (binding.REWARD_F32_FIELDS, np.float32),
        "coefs_f32": (binding.NUM_REWARD_COEFS, np.float32),
    }
    agent_capacity = max(len(scenario["agents"] or []) for scenario in env.get_state())
    traffic_capacity = max(max(len(scenario["traffic_elements"] or []) for scenario in env.get_state()), 1)
    frames = {
        key: np.zeros((env.num_envs, traffic_capacity if key == "traffic_i16" else agent_capacity, fields), dtype)
        for key, (fields, dtype) in frame_arrays.items()
    }
    tracker = CrashEventTracker(env.num_envs, agent_capacity)
    for _ in range(cli_args.steps):
        with torch.no_grad():
            logits, _ = policy.forward_eval(torch.as_tensor(obs))
            _, _, _, continuous_action = opengigaflow.pytorch.sample_logits(logits, env_continuous=True, policy=policy)
        actions = continuous_action.reshape(env.actions.shape).float().numpy()
        obs, _, _, _, _ = env.step(np.clip(actions, -1.0, 1.0))
        env.get_obs_html_frame(*frames.values())
        tracker.observe_frame(frames["agent_i32"], frames["metrics_f32"], frames["coefs_f32"])
    env.close()

    report = {
        "checkpoint": str(cli_args.checkpoint),
        "steps": cli_args.steps,
        "seed": cli_args.seed,
        "population_ranges": dict(cli_args.population_range),
        "thresholds": list(DEFAULT_COEF_THRESHOLDS),
        "collisions_by_collision_coef": attribute_collisions(tracker, UNIFORM_REWARD_COEF_IDX["collision"]),
        "offroad_by_offroad_coef": attribute_offroad(tracker, UNIFORM_REWARD_COEF_IDX["offroad"]),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if cli_args.output:
        Path(cli_args.output).write_text(text + "\n")


if __name__ == "__main__":
    main()
