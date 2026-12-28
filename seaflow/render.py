"""Records one SeaFlow env and writes a self-contained HTML/SVG playback with COLREGs roles coloured per ship."""

import argparse
import json

import numpy as np

from seaflow.ais import load_scenario
from seaflow.env import DT_SECONDS, SeaFlowEnv
from seaflow.evaluate import load_policy, policy_actions


CONTROLLER_NAMES = ("policy", "straight", "rule_based", "sbmpc", "replay")

HTML_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SeaFlow episode</title>
<style>
body { font-family: system-ui, sans-serif; background: #0b1a2a; color: #dde6ee; margin: 16px; }
svg { background: #12324f; border: 1px solid #2c4d6c; }
.legend span { margin-right: 16px; }
</style></head><body>
<h3>SeaFlow: __TITLE__</h3>
<div><button id="play">pause</button> <input id="slider" type="range" min="0" value="0" style="width:600px">
<span id="clock"></span></div>
<div class="legend"><span style="color:#f2f2f2">&#9650; no encounter</span><span style="color:#ffb347">&#9650; give way</span>
<span style="color:#7ad3ff">&#9650; stand on</span><span style="color:#c39bff">&#9650; head-on</span>
<span style="color:#ff5c5c">&#9650; violated</span><span>&#9675; goal</span></div>
<svg id="sea" width="720" height="720"></svg>
<script>
const data = __DATA__;
const svg = document.getElementById("sea"), slider = document.getElementById("slider");
const scale = 720 / data.world_size_m, NS = "http://www.w3.org/2000/svg";
slider.max = data.frames.length - 1;
function el(tag, attrs) { const node = document.createElementNS(NS, tag);
  for (const key in attrs) node.setAttribute(key, attrs[key]); svg.appendChild(node); return node; }
function colour(roles) {
  if (roles.some(r => r & 0x80)) return "#ff5c5c";
  const base = roles.map(r => r & 0x7f);
  if (base.includes(1)) return "#ffb347"; if (base.includes(3)) return "#c39bff";
  if (base.includes(2)) return "#7ad3ff"; return "#f2f2f2"; }
function draw(index) {
  svg.innerHTML = ""; const frame = data.frames[index];
  for (const [x, y, r] of data.islands) el("circle", {cx: x * scale, cy: 720 - y * scale, r: r * scale, fill: "#6b8f4e"});
  frame.ships.forEach((ship, shipIdx) => {
    const trail = data.frames.slice(Math.max(0, index - 60), index + 1).map(f => f.ships[shipIdx]).filter(s => s[0]);
    const respawn = trail.findLastIndex((s, i) => i > 0 && Math.hypot(s[1] - trail[i - 1][1], s[2] - trail[i - 1][2]) > 200);
    const points = trail.slice(Math.max(respawn, 0)).map(s => `${s[1] * scale},${720 - s[2] * scale}`).join(" ");
    el("polyline", {points: points, fill: "none", stroke: "#4f7799", "stroke-width": 1});
    if (!ship[0]) return;
    const [_, x, y, heading, speed, length, gx, gy, roles, controller] = ship;
    const size = Math.max(5, length * scale * 1.5), px = x * scale, py = 720 - y * scale;
    const deg = -heading * 180 / Math.PI;
    el("polygon", {points: `${size},0 ${-size * 0.6},${size * 0.45} ${-size * 0.6},${-size * 0.45}`,
      transform: `translate(${px},${py}) rotate(${deg})`, fill: colour(roles),
      stroke: controller === 0 ? "#ffffff" : "none", "stroke-width": 1.5});
    if (gx !== null) el("circle", {cx: gx * scale, cy: 720 - gy * scale, r: 3, fill: "none", stroke: "#8fa9c0"});
  });
  document.getElementById("clock").textContent = `t = ${(index * data.dt_s / 60).toFixed(1)} min`; }
let playing = true, index = 0;
document.getElementById("play").onclick = () => { playing = !playing;
  document.getElementById("play").textContent = playing ? "pause" : "play"; };
slider.oninput = () => { index = +slider.value; draw(index); };
setInterval(() => { if (!playing) return; index = (index + 1) % data.frames.length; slider.value = index; draw(index); }, 60);
draw(0);
</script></body></html>
"""


def record_frames(env, policy, step_count, greedy):
    observations = env.reset()
    frames = []
    for _ in range(step_count):
        state = env.env_state(0)
        frames.append({"ships": [encode_ship(ship) for ship in state["ships"]]})
        observations, _, _ = env.step(policy_actions(policy, observations, greedy))
    return frames, state["islands"]


def encode_ship(ship):
    roles = [int(role) for role in ship["roles"]] if ship["active"] else []
    goal_x_m = round(ship["goal_x_m"], 1) if ship["controller"] != CONTROLLER_NAMES.index("replay") else None
    goal_y_m = round(ship["goal_y_m"], 1) if goal_x_m is not None else None
    return [
        int(ship["active"]),
        round(ship["x_m"], 1),
        round(ship["y_m"], 1),
        round(ship["heading_rad"], 3),
        round(ship["speed_mps"], 2),
        round(ship["length_m"], 1),
        goal_x_m,
        goal_y_m,
        roles,
        int(ship["controller"]),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render one SeaFlow episode to HTML")
    parser.add_argument("--output", required=True)
    parser.add_argument("--controller", default="rule_based", choices=("policy", "straight", "rule_based", "sbmpc"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--ships", type=int, default=16)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--world-size-m", type=float, default=8000.0)
    parser.add_argument("--scenario", help="replay .npz from seaflow.ais instead of self-play")
    args = parser.parse_args(argv)
    if args.controller == "policy" and not args.checkpoint:
        parser.error("--controller policy needs --checkpoint")
    policy = load_policy(args.checkpoint) if args.checkpoint else None
    if args.scenario:
        scenario = load_scenario(args.scenario)
        ship_count, step_count = scenario["valid"].shape
        world_size_m = float(scenario["world_size_m"])
        env = SeaFlowEnv(
            1,
            ship_count,
            seed=args.seed,
            mode="replay",
            ego_controller=args.controller,
            reward_conditioning=False,
            world_size_m=world_size_m,
        )
        env.set_replay(0, scenario)
        title = f"AIS replay, ego = {args.controller}"
    else:
        step_count, world_size_m = args.steps, args.world_size_m
        env = SeaFlowEnv(
            1,
            args.ships,
            seed=args.seed,
            ego_controller=args.controller,
            other_controller=args.controller,
            reward_conditioning=False,
            world_size_m=world_size_m,
        )
        title = f"self-play, all ships = {args.controller}"
    frames, islands = record_frames(env, policy, step_count, greedy=True)
    data = {"world_size_m": world_size_m, "dt_s": DT_SECONDS, "islands": islands, "frames": frames}
    html = HTML_TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(args.output, "w") as output_file:
        output_file.write(html)
    print(f"wrote {args.output}: {len(frames)} frames, {np.mean([len(f['ships']) for f in frames]):.0f} ships")


if __name__ == "__main__":
    main()
