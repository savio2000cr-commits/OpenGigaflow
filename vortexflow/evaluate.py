"""Fixed-seed VortexFlow benchmark: no control, tuned lift feedback, and the trained shared jet policy."""

import argparse
import json

import numpy as np
import torch

from vortexflow.env import VortexFlowEnv, summarize_log
from vortexflow.policy import JetPolicy


FEEDBACK_GAINS = (-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0)
REPORTED_METRICS = (
    "drag_coefficient",
    "uncontrolled_drag_coefficient",
    "drag_reduction_percent",
    "mean_abs_lift_coefficient",
    "mean_jet_speed_fraction",
    "divergences_per_episode",
)


def load_policy(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy = JetPolicy()
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy, checkpoint["config"]


def run_controller(env, controller, episode_count, policy=None, feedback_gain=0.0, greedy=True, fixed_actions=None):
    """fixed_actions holds one action level per jet, repeated in every env; returns metrics and the actions taken."""
    env.set_controller(controller, feedback_gain)
    observations = env.reset()
    env.pop_log()
    taken = []
    for _ in range(episode_count * env.episode_steps):
        actions = np.zeros(env.agent_count, dtype=np.int32)
        if fixed_actions is not None:
            actions = np.tile(fixed_actions, env.env_count)
        if policy is not None:
            with torch.no_grad():
                actions = policy.act(torch.from_numpy(observations), greedy=greedy)[0].numpy()
        observations, _, _ = env.step(actions)
        taken.append(actions.reshape(env.env_count, env.jet_count))
    metrics = summarize_log(env.pop_log())
    taken = np.array(taken)
    metrics["jet_action_time_std"] = float(taken.std(axis=0).mean())
    return metrics, taken


def format_table(rows):
    lines = ["| controller | " + " | ".join(REPORTED_METRICS) + " |", "|---" * (len(REPORTED_METRICS) + 1) + "|"]
    for name, metrics in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{metrics[key]:.3f}" for key in REPORTED_METRICS) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="VortexFlow benchmark")
    parser.add_argument("--checkpoint", help="policy.pt from vortexflow.train; without it only baselines run")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--env-count", type=int, default=16)
    parser.add_argument("--jet-count", type=int, default=8)
    parser.add_argument("--reynolds-min", type=float, default=80.0)
    parser.add_argument("--reynolds-max", type=float, default=120.0)
    parser.add_argument("--level-count", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=40000)
    parser.add_argument("--action-interval", type=int, default=50)
    parser.add_argument("--episode-steps", type=int, default=80)
    parser.add_argument("--episode-count", type=int, default=2)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    env = VortexFlowEnv(
        args.env_count,
        jet_count=args.jet_count,
        seed=args.seed,
        controller="zero",
        reward_conditioning=False,
        reynolds_min=args.reynolds_min,
        reynolds_max=args.reynolds_max,
        level_count=args.level_count,
        warmup_steps=args.warmup_steps,
        warmup_average_steps=args.warmup_steps // 4,
        action_interval=args.action_interval,
        episode_steps=args.episode_steps,
        thread_count=args.thread_count,
    )
    env.episode_steps = args.episode_steps
    results = {"no control": run_controller(env, "zero", args.episode_count)[0]}
    feedback = {
        gain: run_controller(env, "lift_feedback", args.episode_count, feedback_gain=gain)[0] for gain in FEEDBACK_GAINS
    }
    best_gain = max(feedback, key=lambda gain: feedback[gain]["drag_reduction_percent"])
    results[f"lift feedback, best gain {best_gain:+.1f}"] = feedback[best_gain]
    if args.checkpoint:
        policy, _ = load_policy(args.checkpoint)
        for mode, greedy in (("sampled", False), ("greedy", True)):
            metrics, taken = run_controller(env, "policy", args.episode_count, policy=policy, greedy=greedy)
            results[f"shared jet policy, {mode}"] = metrics
            frozen_actions = np.rint(taken.mean(axis=(0, 1))).astype(np.int32)
            results[f"its mean jet pattern held constant ({mode})"] = run_controller(
                env, "policy", args.episode_count, fixed_actions=frozen_actions
            )[0]
    print(
        "Reynolds levels:",
        ", ".join(f"Re {level['reynolds']:.0f}: Cd {level['drag_ref']:.3f}" for level in env.levels()),
    )
    print(format_table(results))
    print(
        "lift feedback sweep:",
        {gain: round(metrics["drag_reduction_percent"], 2) for gain, metrics in feedback.items()},
    )
    if args.output_json:
        with open(args.output_json, "w") as output_file:
            json.dump(
                {"results": results, "feedback_sweep": {str(gain): m for gain, m in feedback.items()}},
                output_file,
                indent=2,
            )


if __name__ == "__main__":
    main()
