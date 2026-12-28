# SeaFlow: GigaFlow self-play for COLREGs ship collision avoidance

SeaFlow moves OpenGigaFlow's recipe from road driving to ships. A batched C simulator runs many ships per world,
every ship is an agent of one shared policy, and PPO trains it by self-play with no human data. A COLREGs layer
classifies every encounter (head-on, crossing, overtaking), assigns give-way and stand-on roles, and detects rule
breaches the way OpenGigaFlow detects traffic infractions. An AIS replay mode re-drives one logged vessel among
logged traffic, the maritime counterpart of OpenGigaFlow's nuPlan replay.

It lives next to OpenGigaFlow and shares none of its code paths; `engine/rng.h` is copied from
`opengigaflow/ocean/drive/`.

## How each GigaFlow principle transfers

| GigaFlow (driving) | SeaFlow (ships) | Where |
|---|---|---|
| Batched C simulator, Python binding, no allocation in `c_step` | Up to 64 ships per world, 5 s steps with 5 physics substeps; about 400k ship-steps/s on one core | `engine/seaflow.h` |
| Kinematic bicycle model with randomized vehicle parameters | First-order Nomoto steering, rate-limited rudder, first-order speed response; length, top speed and Nomoto K', T' randomized per ship | `integrate_dynamics` |
| Self-play: every car is the same policy | Every ship is the same policy; ships respawn on contact, get a new goal on arrival | `finish_ship_step` |
| Procedural maps, random goals | Random islands, goals 2–6 km away, and half of all spawns placed on a collision course (head-on, crossing or overtaking, meeting in 5–15 min) | `spawn_ship_encounter` |
| Traffic lights and right-of-way rules | COLREGs rules 13–17: overtaking (more than 22.5° abaft the beam and faster), head-on (±10°), crossing (other ship on the starboard side gives way); collision risk from DCPA/TCPA | `classify_encounter`, `pair_has_collision_risk` |
| Infractions (red lights, off-road) | Give-way ship turning to port, stand-on ship changing course or speed before close quarters, give-way ship crossing ahead; collisions, groundings, leaving the map | `detect_violations`, `detect_contacts` |
| Minimal reward | Progress toward goal, goal bonus, contact penalty (dominant), near-miss, COLREGs breaches, rudder comfort | `compute_reward` |
| Reward conditioning | The collision, COLREGs, progress and comfort weights are sampled per ship and observed, so one network covers cautious to assertive styles; fixed at 1 for evaluation | `sample_reward_weights` |
| Slot encoder with masked max-pool | Ego features + 12 nearest ships (relative state, DCPA, TCPA, role) + 4 islands, shared per-entity MLPs, masked max-pool | `policy.py` |
| Discrete action grid | 7 autopilot course offsets from the goal bearing (±90°, ±45°, ±20°, 0) × slower / hold / faster | `policy_course_action` |
| PPO with advantage filtering | Same filter (β = 0.25, scale = 0.01), GAE, cosine learning rate | `train.py` |
| IDM/PDM rule-based baselines | Straight-to-goal, a rule-based COLREGs controller and a scenario-based MPC (SB-MPC) planner | `straight_action`, `rule_based_action`, `sbmpc_action` |
| nuPlan log replay | AIS (MarineCadastre CSV) → validated replay scenario; ego re-driven, the rest replayed | `ais.py`, `set_replay` |
| Fail-fast validation of untrusted input, determinism | Config, actions, replay arrays and AIS files are validated before use; one seeded RNG per world; determinism is tested | `binding.c`, `ais.py`, `tests/` |

## Planning

There is no global planner. Each ship heads for a goal point: random in self-play, the logged final position in
replay. There is no route search, no shipping lanes and no traffic separation schemes; islands are avoided
reactively. OpenGigaFlow's lane graph and route following are not ported.

Local control is one of four controllers:

- **Learned policy.** Every 5 s it picks a course offset from the goal bearing and a speed change. An autopilot
  (proportional heading control onto the 7 rudder levels) turns the course into rudder. It plans nothing explicitly;
  avoidance and rule-following are learned from the reward.
- **Rule-based baseline.** A reactive heuristic: steer to the goal; when giving way with collision risk, commit to a
  heading 30° to starboard until the encounter clears; when standing on, hold the course and speed from the start
  of the encounter; hard starboard in extremis; turn away from islands and the map edge 1.5 km ahead. It is not a
  velocity-obstacle, potential-field or MPC planner, so it is a weak classical baseline. In dense traffic it spirals:
  ships are in some encounter 88% of the time, every new give-way re-arms a 30° starboard turn from the current
  heading, and 46% of the time a ship points more than 90° away from its goal.
- **SB-MPC baseline.** A scenario-based model predictive controller in the style of Johansen et al. (2016). Every
  5 s it scores 22 candidates: the policy's 7 course offsets from the goal bearing × 3 target speeds (40%, 70%,
  100% of top speed), plus "keep course and speed". Each candidate is rolled out for 10 minutes against
  constant-velocity predictions of every other ship. The own ship first turns along the chord at its full-rudder
  turn rate (from its Nomoto gain) and then holds the candidate; ignoring that lag left collisions at 0.73 per
  ship-hour, modelling it cut them to 0.3. The cost adds a closest-approach term (600 m safety distance, weighted
  toward near-term threats), islands or the map edge after the turn, COLREGs terms (turning to port while giving
  way, crossing ahead of the stand-on ship, manoeuvring while standing on), deviation from the goal bearing, speed
  loss, and a small penalty for switching candidates. It is the fair classical comparison.
- **Straight baseline.** Steers to the goal and ignores other ships.

## Usage

```bash
cd seaflow && python setup.py build_ext --inplace --force && cd ..   # needs numpy and torch
export PYTHONPATH=$PWD
python -m pytest seaflow/tests
python -m seaflow.train --run-dir runs/sea --total-updates 600
python -m seaflow.imitate --run-dir runs/sea_bc   # optional SB-MPC warm start for --init-checkpoint
python -m seaflow.evaluate --checkpoint runs/sea/policy.pt [--replay-glob 'scenarios/*.npz']
python -m seaflow.render --output episode.html --controller policy --checkpoint runs/sea/policy.pt
python -m seaflow.ais AIS_2023_01_01.csv scenario.npz --start 2023-01-01T08:00:00 --duration-s 1800 \
    --center-lat 37.80 --center-lon -122.45 --world-size-m 16000
```

`seaflow.ais` takes a MarineCadastre daily CSV and cuts a square world around a centre point. It drops unusable reports (unavailable SOG/COG, missing length, outside the
window), interpolates each vessel onto the 5 s grid (gaps over 3 min stay invalid), picks as ego the moving vessel
observed for the whole window with the closest approach to another vessel, and validates the result.

## Results

Fixed-seed benchmark (`python -m seaflow.evaluate --sample`): 16 worlds × 24 ships in 8 × 8 km, up to 4 islands,
half of all spawns on a collision course, 2 hours per world (768 ship-hours), reward weights fixed at 1. The policy
was trained from scratch by self-play for 600 PPO updates (29M transitions, 52 min on 4 CPU cores) and samples its
actions. Rates are per ship-hour; "contacts" sums collisions, groundings and leaving the map; "near miss" is minutes
per ship-hour inside the near-miss distance; "violated" is the fraction of a ship's encounters in which it broke its
own COLREGs role.

**Self-play, every ship runs the same controller**

| controller | collisions | groundings | off map | contacts | near miss | goals | violated |
|---|---|---|---|---|---|---|---|
| straight to goal | 3.09 | 0.58 | 0.22 | 3.89 | 5.4 | 4.07 | 0.20 |
| rule-based COLREGs | 0.70 | 0.30 | 0.48 | 1.48 | 3.2 | 0.47 | 0.36 |
| SB-MPC | **0.40** | 0.22 | 0.25 | 0.88 | **1.5** | **1.61** | 0.45 |
| policy | 0.56 | 0.25 | **0.07** | 0.88 | 5.0 | 0.49 | 0.34 |

**One ship per world runs the controller among background ships** (128 ship-hours for that ship)

| controller | among rule-based: contacts | goals | among SB-MPC: contacts | goals |
|---|---|---|---|---|
| straight to goal | 2.13 | 4.53 | 1.88 | 4.92 |
| rule-based COLREGs | 1.48 | 0.49 | 1.19 | 0.52 |
| SB-MPC | 1.09 | 1.67 | 0.86 | 1.60 |
| policy | 1.09 | 0.29 | 1.03 | 0.36 |

Reading:

- **The learned policy does not beat the classical planner.** SB-MPC has 28% fewer collisions, a third of the
  near-miss time and 3.3× the goals at the same contact rate. The policy only leaves the map less often.
- The policy beats the rule-based baseline: 40% fewer contacts at the same goal rate. That baseline spirals in dense
  traffic (see Planning), so it was a weak yardstick.
- COLREGs compliance is poor for every controller. SB-MPC breaches more roles (45%) because it trades rule terms
  against collision risk; at this density most breaches come from multi-ship conflicts.
- Straight-to-goal shows the density: almost 4 contacts per ship-hour without avoidance.
- The AIS replay benchmark ran only on one synthetic scenario (see Limitations), so it is not reported.

**Warm-starting from SB-MPC did not help.** `seaflow/imitate.py` records SB-MPC self-play (768k decisions), trains
the policy to copy its actions and the critic to fit its returns, and `seaflow.train --init-checkpoint` then
fine-tunes by self-play. The clone matched only 41% of SB-MPC's decisions: many depend on the planner's "keep the
previous candidate" state and on in-between headings that the 7 course offsets cannot express. It reached 2.1 goals
per ship-hour but collided 2.3 times. After 400 PPO updates (20M transitions) it had 0.90 collisions, 1.28 contacts
and 0.61 goals per ship-hour: worse than the policy trained from scratch.

## What went wrong on the way

- **Ramming paid.** With a contact penalty of 2, one goal (about +4 counting progress) was worth two collisions,
  so a policy that drove through traffic scored best. The contact penalty is now 10.
- **Raw rudder actions did not train.** With 7 rudder angles as actions, PPO could not learn even single-ship goal
  seeking within 30M transitions: a rudder change acts on heading only after several steps, and holding one rudder
  angle (circling) avoided both the comfort penalty and leaving the map. A hand-written policy that steers from the
  same observation reached about 4 goals per ship-hour, so the observation was fine. Autopilot course offsets made
  credit assignment immediate: 4–5 goals per ship-hour after 1M transitions with light traffic.
- **Shared actor-critic trunk.** Contact penalties make value-loss gradients about 15× the policy gradient. Actor
  and critic now have separate encoders.

## Limitations

- No real AIS data has been run: the session that built this could not download MarineCadastre files. The replay
  path is tested on synthetic AIS CSVs only.
- Training used 4 CPU cores, about 30M transitions. GigaFlow used billions of simulated kilometres on GPUs.
- SB-MPC predicts other ships at constant velocity and approximates its own turn as a chord; it does not model
  their reactions, so its numbers are a strong but not optimal classical reference.
- Rules 13–17 only: no restricted visibility (rule 19), no narrow channels or traffic separation schemes
  (rules 9–10), no vessel-type priorities (rule 18), and no wind or current.
- The violation metric is strict: in multi-ship conflicts a ship can be stand-on toward one vessel and give-way
  toward another, and any manoeuvre then breaches one of the two roles.
