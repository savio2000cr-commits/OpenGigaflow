"""Per-Reynolds-number benchmark of trained jet policies, optionally with the Reynolds input hidden."""

import argparse
import json

import torch

from vortexflow.env import OBS_JET_OFFSET, VortexFlowEnv, summarize_log
from vortexflow.evaluate import load_policy


REYNOLDS_FEATURE_IDX = OBS_JET_OFFSET + 5
HIDDEN_REYNOLDS_FEATURE = 0.0


def run_policy(env, policy, episode_count, hide_reynolds):
    env.set_controller("policy")
    observations = env.reset()
    env.pop_log()
    for _ in range(episode_count * env.episode_steps):
        policy_input = observations.copy()
        if hide_reynolds:
            policy_input[:, REYNOLDS_FEATURE_IDX] = HIDDEN_REYNOLDS_FEATURE
        with torch.no_grad():
            actions = policy.act(torch.from_numpy(policy_input), greedy=True)[0].numpy()
        observations, _, _ = env.step(actions)
    return summarize_log(env.pop_log())


def main(argv=None):
    parser = argparse.ArgumentParser(description="VortexFlow per-Reynolds-number policy benchmark")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="policy.pt files; named by their run directory")
    parser.add_argument("--reynolds", type=float, nargs="+", default=[50, 70, 90, 110, 130, 150, 170, 190, 200])
    parser.add_argument("--hide-reynolds", action="store_true", help="also run each policy with Re fixed to 100")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--env-count", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=40000)
    parser.add_argument("--episode-steps", type=int, default=80)
    parser.add_argument("--episode-count", type=int, default=2)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    policies = {path.rstrip("/").split("/")[-2]: load_policy(path)[0] for path in args.checkpoints}
    variants = [(name, False) for name in policies] + [(name, True) for name in policies if args.hide_reynolds]
    results = {}
    for reynolds in args.reynolds:
        env = VortexFlowEnv(
            args.env_count,
            seed=args.seed,
            controller="zero",
            reward_conditioning=False,
            reynolds_min=reynolds,
            reynolds_max=reynolds,
            level_count=1,
            warmup_steps=args.warmup_steps,
            warmup_average_steps=args.warmup_steps // 4,
            episode_steps=args.episode_steps,
            thread_count=args.thread_count,
        )
        env.episode_steps = args.episode_steps
        row = {"uncontrolled_drag_coefficient": env.levels()[0]["drag_ref"]}
        for name, hide_reynolds in variants:
            metrics = run_policy(env, policies[name], args.episode_count, hide_reynolds)
            row[f"{name}, Re hidden" if hide_reynolds else name] = {
                key: metrics[key]
                for key in ("drag_reduction_percent", "mean_abs_lift_coefficient", "divergences_per_episode")
            }
        results[reynolds] = row
        cells = [
            f"{key}: {value['drag_reduction_percent']:.1f}%" for key, value in row.items() if isinstance(value, dict)
        ]
        print(f"Re {reynolds:.0f} (Cd {row['uncontrolled_drag_coefficient']:.3f}): " + ", ".join(cells), flush=True)
    if args.output_json:
        with open(args.output_json, "w") as output_file:
            json.dump({str(key): value for key, value in results.items()}, output_file, indent=2)


if __name__ == "__main__":
    main()
