"""Warm start: clone the SB-MPC baseline's actions and fit the critic to its discounted returns."""

import argparse
import json
import os
import time

import numpy as np
import torch

from seaflow.env import SeaFlowEnv
from seaflow.policy import SeaPolicy


def collect_demonstrations(args):
    env = SeaFlowEnv(
        args.env_count,
        args.ships_per_env,
        seed=args.seed,
        ego_controller="sbmpc",
        other_controller="sbmpc",
        reward_conditioning=bool(args.reward_conditioning),
        max_islands=args.max_islands,
        scenario_steps=args.scenario_steps,
        world_size_m=args.world_size_m,
        encounter_spawn_probability=args.encounter_spawn_probability,
    )
    observations = np.zeros((args.collect_steps, env.agent_count, env.observations.shape[1]), dtype=np.float16)
    actions = np.zeros((args.collect_steps, env.agent_count), dtype=np.int64)
    rewards = np.zeros((args.collect_steps, env.agent_count), dtype=np.float32)
    terminals = np.zeros((args.collect_steps, env.agent_count), dtype=np.float32)
    env.reset()
    idle_actions = np.zeros(env.agent_count, dtype=np.int32)
    for step_idx in range(args.collect_steps):
        observations[step_idx] = env.observations
        env.step(idle_actions)
        actions[step_idx] = env.expert_actions
        rewards[step_idx] = env.rewards
        terminals[step_idx] = env.terminals
    returns = np.zeros_like(rewards)
    running_return = np.zeros(env.agent_count, dtype=np.float32)
    for step_idx in reversed(range(args.collect_steps)):
        running_return = rewards[step_idx] + args.gamma * running_return * (1.0 - terminals[step_idx])
        returns[step_idx] = running_return
    # the last horizon has truncated returns
    kept_steps = args.collect_steps - args.truncation_steps
    return (
        observations[:kept_steps].reshape(-1, observations.shape[-1]),
        actions[:kept_steps].ravel(),
        returns[:kept_steps].ravel(),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Clone the SB-MPC baseline into a SeaPolicy")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--env-count", type=int, default=16)
    parser.add_argument("--ships-per-env", type=int, default=24)
    parser.add_argument("--max-islands", type=int, default=4)
    parser.add_argument("--world-size-m", type=float, default=8000.0)
    parser.add_argument("--encounter-spawn-probability", type=float, default=0.5)
    parser.add_argument("--scenario-steps", type=int, default=720)
    parser.add_argument("--reward-conditioning", type=int, default=1)
    parser.add_argument("--collect-steps", type=int, default=2400)
    parser.add_argument("--truncation-steps", type=int, default=400)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--minibatch-size", type=int, default=8192)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.collect_steps <= args.truncation_steps or min(args.env_count, args.epochs, args.minibatch_size) <= 0:
        parser.error(
            "collect-steps must exceed truncation-steps; env-count, epochs and minibatch-size must be positive"
        )
    return args


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.run_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    with open(os.path.join(args.run_dir, "config.json"), "w") as config_file:
        json.dump(vars(args), config_file, indent=2)
    start_time = time.time()
    observations, actions, returns = collect_demonstrations(args)
    print(f"collected {len(actions):,} SB-MPC decisions in {time.time() - start_time:.0f}s", flush=True)
    sample_count = len(actions)
    permutation = np.random.default_rng(args.seed).permutation(sample_count)
    validation_count = int(args.validation_fraction * sample_count)
    validation_idx, train_idx = permutation[:validation_count], permutation[validation_count:]
    observations = torch.from_numpy(observations)
    actions = torch.from_numpy(actions)
    returns = torch.from_numpy(returns)
    policy = SeaPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)
    batches_per_epoch = (len(train_idx) + args.minibatch_size - 1) // args.minibatch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * batches_per_epoch)
    for epoch_idx in range(args.epochs):
        policy.train()
        shuffled_idx = torch.from_numpy(
            train_idx[np.random.default_rng(args.seed + epoch_idx).permutation(len(train_idx))]
        )
        for start in range(0, len(shuffled_idx), args.minibatch_size):
            batch_idx = shuffled_idx[start : start + args.minibatch_size]
            logits, values = policy(observations[batch_idx].float())
            action_loss = torch.nn.functional.cross_entropy(logits, actions[batch_idx])
            value_loss = 0.5 * ((values - returns[batch_idx]) ** 2).mean()
            optimizer.zero_grad()
            (action_loss + value_loss).backward()
            optimizer.step()
            scheduler.step()
        policy.eval()
        with torch.no_grad():
            batch_idx = torch.from_numpy(validation_idx)
            logits, values = policy(observations[batch_idx].float())
            accuracy = (logits.argmax(dim=-1) == actions[batch_idx]).float().mean().item()
            validation_value_loss = 0.5 * ((values - returns[batch_idx]) ** 2).mean().item()
        print(
            f"epoch {epoch_idx} action_loss {action_loss.item():.3f} val_accuracy {accuracy:.3f} "
            f"val_value_loss {validation_value_loss:.3f} t={time.time() - start_time:.0f}s",
            flush=True,
        )
    torch.save({"policy": policy.state_dict(), "config": vars(args)}, os.path.join(args.run_dir, "policy.pt"))


if __name__ == "__main__":
    main()
