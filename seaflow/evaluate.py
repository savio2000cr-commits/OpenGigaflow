"""Fixed-seed SeaFlow benchmarks: homogeneous self-play, policy among rule-based ships, and AIS replay."""

import argparse
import glob
import json

import numpy as np
import torch

from seaflow.ais import load_scenario
from seaflow.env import SeaFlowEnv, summarize_log
from seaflow.policy import SeaPolicy


SELFPLAY_CONTROLLERS = ("straight", "rule_based", "sbmpc", "policy")
BACKGROUND_CONTROLLERS = ("rule_based", "sbmpc")
MIXED_ENV_MULTIPLIER = 4
REPORTED_METRICS = (
    "collisions_per_ship_hour",
    "groundings_per_ship_hour",
    "offmap_per_ship_hour",
    "near_miss_minutes_per_ship_hour",
    "goals_per_ship_hour",
    "violated_encounter_fraction",
    "crossing_ahead_per_encounter",
    "ship_hours",
)


def load_policy(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy = SeaPolicy()
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy


def policy_actions(policy, observations, greedy):
    if policy is None:
        return np.zeros(len(observations), dtype=np.int32)
    with torch.no_grad():
        actions, _, _, _ = policy.act(torch.from_numpy(observations), greedy=greedy)
    return actions.numpy()


def run_selfplay(policy, args, ego_controller, other_controller, env_count):
    env = SeaFlowEnv(
        env_count,
        args.ships_per_env,
        seed=args.seed,
        ego_controller=ego_controller,
        other_controller=other_controller,
        reward_conditioning=False,
        max_islands=args.max_islands,
        scenario_steps=args.scenario_steps,
        world_size_m=args.world_size_m,
        encounter_spawn_probability=args.encounter_spawn_probability,
    )
    observations = env.reset()
    for _ in range(args.scenario_count * args.scenario_steps):
        observations, _, _ = env.step(policy_actions(policy, observations, args.greedy))
    return {name: summarize_log(log) for name, log in env.pop_logs_by_controller().items() if log["ship_hours"] > 0}


def run_replay(policy, args, ego_controller, scenario_paths):
    totals = None
    for scenario_path in scenario_paths:
        scenario = load_scenario(scenario_path)
        ship_count, step_count = scenario["valid"].shape
        env = SeaFlowEnv(
            1,
            ship_count,
            seed=args.seed,
            mode="replay",
            ego_controller=ego_controller,
            reward_conditioning=False,
            world_size_m=float(scenario["world_size_m"]),
        )
        env.set_replay(0, scenario)
        observations = env.reset()
        for _ in range(step_count):
            observations, _, _ = env.step(policy_actions(policy, observations, args.greedy))
        log = env.pop_log(ego_controller)
        totals = log if totals is None else {key: totals[key] + log[key] for key in totals}
    summary = summarize_log(totals)
    summary["scenarios"] = len(scenario_paths)
    summary["goal_fraction"] = totals["goals"] / max(totals["ship_episodes"], 1.0)
    return summary


def format_table(title, rows):
    lines = [
        f"## {title}",
        "",
        "| run | " + " | ".join(REPORTED_METRICS) + " |",
        "|---" * (len(REPORTED_METRICS) + 1) + "|",
    ]
    for run_name, metrics in rows.items():
        lines.append(f"| {run_name} | " + " | ".join(f"{metrics[key]:.3f}" for key in REPORTED_METRICS) + " |")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SeaFlow benchmarks")
    parser.add_argument("--checkpoint", help="policy.pt from seaflow.train; without it only baselines run")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--env-count", type=int, default=16)
    parser.add_argument("--ships-per-env", type=int, default=24)
    parser.add_argument("--max-islands", type=int, default=4)
    parser.add_argument("--world-size-m", type=float, default=8000.0)
    parser.add_argument("--encounter-spawn-probability", type=float, default=0.5)
    parser.add_argument("--scenario-steps", type=int, default=720)
    parser.add_argument("--scenario-count", type=int, default=2)
    parser.add_argument("--replay-glob", help="glob of .npz scenarios made by seaflow.ais")
    parser.add_argument("--sample", dest="greedy", action="store_false", help="sample policy actions instead of argmax")
    parser.add_argument("--output-json")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    policy = load_policy(args.checkpoint) if args.checkpoint else None
    controllers = [name for name in SELFPLAY_CONTROLLERS if name != "policy" or policy is not None]
    results = {"selfplay": {}, "mixed": {}, "replay": {}}
    for controller in controllers:
        results["selfplay"][controller] = run_selfplay(policy, args, controller, controller, args.env_count)[controller]
    for background in BACKGROUND_CONTROLLERS:
        for controller in controllers:
            results["mixed"][f"{controller} among {background}"] = run_selfplay(
                policy, args, controller, background, args.env_count * MIXED_ENV_MULTIPLIER
            )[controller]
    scenario_paths = sorted(glob.glob(args.replay_glob)) if args.replay_glob else []
    for controller in controllers if scenario_paths else []:
        results["replay"][controller] = run_replay(policy, args, controller, scenario_paths)
    print(format_table("Self-play: every ship runs the same controller", results["selfplay"]))
    print()
    print(
        format_table(
            "Mixed: ship 0 of each env runs the controller among background ships (ship 0 metrics)", results["mixed"]
        )
    )
    if results["replay"]:
        print()
        print(
            format_table(
                f"AIS replay: ego vessel re-driven among {len(scenario_paths)} logged scenarios", results["replay"]
            )
        )
    if args.output_json:
        with open(args.output_json, "w") as output_file:
            json.dump(results, output_file, indent=2)


if __name__ == "__main__":
    main()
