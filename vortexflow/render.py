"""Animated vorticity GIF: uncontrolled flow on top, the chosen controller below, same Reynolds number and phase."""

import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw

from vortexflow.env import VortexFlowEnv
from vortexflow.evaluate import load_policy


PIXELS_PER_CELL = 3
VORTICITY_COLOR_LIMIT = 0.02
SOLID_COLOR = (60, 60, 60)
LABEL_COLOR = (20, 20, 20)
FRAME_DURATION_MS = 80


def vorticity_image(field, label):
    ux, uy = field["ux"], field["uy"]
    vorticity = np.gradient(uy, axis=1) - np.gradient(ux, axis=0)
    scaled = np.clip(vorticity / VORTICITY_COLOR_LIMIT, -1.0, 1.0)
    red = np.where(scaled > 0, 255, 255 * (1 + scaled))
    blue = np.where(scaled < 0, 255, 255 * (1 - scaled))
    green = 255 * (1 - np.abs(scaled))
    rgb = np.stack([red, green, blue], axis=-1).astype(np.uint8)
    rgb[field["cell_type"] != 0] = SOLID_COLOR
    image = Image.fromarray(rgb[::-1]).resize(
        (rgb.shape[1] * PIXELS_PER_CELL, rgb.shape[0] * PIXELS_PER_CELL), Image.NEAREST
    )
    ImageDraw.Draw(image).text((6, 4), f"{label}  Cd {field['drag']:.2f}  Cl {field['lift']:+.2f}", fill=LABEL_COLOR)
    return image


def make_env(args, controller, feedback_gain=0.0):
    return VortexFlowEnv(
        1,
        jet_count=args.jet_count,
        seed=args.seed,
        controller=controller,
        reward_conditioning=False,
        reynolds_min=args.reynolds,
        reynolds_max=args.reynolds,
        level_count=1,
        warmup_steps=args.warmup_steps,
        warmup_average_steps=args.warmup_steps // 4,
        action_interval=args.action_interval,
        episode_steps=args.steps + 1,
        phase_jitter_steps=0,
        feedback_gain=feedback_gain,
        thread_count=1,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render uncontrolled vs controlled vortex shedding")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", help="policy.pt; without it the lower panel uses lift feedback")
    parser.add_argument("--feedback-gain", type=float, default=-1.0)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--jet-count", type=int, default=8)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--action-interval", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    policy = load_policy(args.checkpoint)[0] if args.checkpoint else None
    baseline_env = make_env(args, "zero")
    controlled_env = make_env(args, "policy" if policy else "lift_feedback", args.feedback_gain)
    label = "shared jet policy" if policy else f"lift feedback, gain {args.feedback_gain:+.1f}"
    baseline_env.reset()
    observations = controlled_env.reset()
    frames = []
    for _ in range(args.steps):
        baseline_env.step(np.zeros(baseline_env.agent_count, dtype=np.int32))
        actions = np.zeros(controlled_env.agent_count, dtype=np.int32)
        if policy is not None:
            with torch.no_grad():
                actions = policy.act(torch.from_numpy(observations), greedy=True)[0].numpy()
        observations, _, _ = controlled_env.step(actions)
        top = vorticity_image(baseline_env.velocity_field(0), "no control")
        bottom = vorticity_image(controlled_env.velocity_field(0), label)
        frame = Image.new("RGB", (top.width, top.height + bottom.height + 4), (255, 255, 255))
        frame.paste(top, (0, 0))
        frame.paste(bottom, (0, top.height + 4))
        frames.append(frame)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=FRAME_DURATION_MS, loop=0)
    print(f"wrote {args.output}: {len(frames)} frames")


if __name__ == "__main__":
    main()
