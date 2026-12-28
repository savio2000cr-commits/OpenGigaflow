# VortexFlow: GigaFlow self-play for active flow control

VortexFlow moves OpenGigaFlow's recipe to fluid dynamics. A batched C lattice-Boltzmann simulator runs many 2D
channel flows past a cylinder at once. Small jets on the cylinder surface are the agents: every jet in every flow is
controlled by one shared policy that sees only the flow near it and in the wake, and PPO trains it to cut drag.
The multi-agent, shared-policy setup follows Vignon et al. (2023, Physics of Fluids), the single-cylinder task
follows Rabault et al. (2019, J. Fluid Mech.).

It lives next to OpenGigaFlow and shares none of its code paths; `engine/rng.h` is copied from
`opengigaflow/ocean/drive/`.

## How each GigaFlow principle transfers

| GigaFlow (driving) | VortexFlow (flow control) | Where |
|---|---|---|
| Batched C simulator, no allocation in the step | D2Q9 lattice Boltzmann, BGK collision, 264 × 50 cells per flow, flows stepped in parallel with OpenMP; about 28 M cell updates/s per core | `engine/vortexflow.h` |
| Every car is the same policy | Every jet is the same policy; it observes 16 probes on two rings around the cylinder in its own frame, 12 wake probes, its angle, drag and lift, its last command and the Reynolds number | `write_observation` |
| Randomized maps and dynamics | Reynolds number drawn from 80–120 per episode, random shedding phase at reset | `reset_env` |
| Minimal reward | Drag below the flow's own uncontrolled mean drag, minus lift and actuation penalties (as in Rabault et al.) | `compute_reward` |
| Reward conditioning | Lift and actuation penalty weights sampled per episode and observed; fixed at 1 for evaluation | `reset_env` |
| Discrete action grid | 5 jet speed levels from −0.5 to +0.5 of the mean inflow speed, ramped over each action interval; jet speeds have their mean removed, so no net mass is injected | `set_jet_targets` |
| Infractions end the episode | A flow whose peak speed passes 0.35 lattice units (numerical breakdown) ends the episode with a −10 reward and is counted | `step_env` |
| PPO with advantage filtering | Same PPO, GAE and advantage filter as SeaFlow; separate actor and critic networks | `train.py` |
| Rule-based baselines | No control, and proportional lift feedback with the gain tuned over 8 values | `evaluate.py` |
| Fail-fast validation | Config, actions and geometry are validated before use; determinism is tested | `binding.c`, `tests/` |

## Physics check

Channel 4 diameters high (blockage 0.25), parabolic inflow, cylinder 12 cells across, 0.05 diameters off the
centre line so shedding starts by itself. Compared with the Schäfer–Turek benchmark (blockage 0.24):

| Case | VortexFlow | Benchmark |
|---|---|---|
| Re 20, drag coefficient (steady) | 5.80 | 5.58 |
| Re 100, mean drag coefficient | 3.48 | about 3.2 |
| Re 100, Strouhal number | 0.30 | 0.30 |

Drag is 4–8% high, as expected at 12 cells per diameter; the shedding frequency matches.

## Usage

```bash
cd vortexflow && python setup.py build_ext --inplace --force && cd ..   # needs numpy, torch, pillow, OpenMP
export PYTHONPATH=$PWD
python -m pytest vortexflow/tests
python -m vortexflow.train --run-dir runs/vortex --total-updates 100
python -m vortexflow.evaluate --checkpoint runs/vortex/policy.pt
python -m vortexflow.train --run-dir runs/vortex_wide --reynolds-min 60 --reynolds-max 180 --level-count 7
python -m vortexflow.reynolds_sweep --checkpoints runs/vortex/policy.pt runs/vortex_wide/policy.pt --hide-reynolds
python -m vortexflow.render --output wake.gif --checkpoint runs/vortex/policy.pt
```

On macOS, OpenMP comes from Homebrew (`brew install libomp`); `setup.py` links it there.

## Results

Fixed-seed benchmark (`python -m vortexflow.evaluate`): 16 flows, Reynolds 80/100/120, 2 episodes of 80 actions
(4000 lattice steps, 8 shedding periods) each, reward weights fixed at 1. The policy trained for 100 PPO updates
(2M jet transitions, 32 min on 4 CPU cores). Drag reduction is against each flow's own uncontrolled mean drag.

![Uncontrolled wake (top) and the shared jet policy (bottom) at Re 100](wake.gif)

| controller | drag reduction | mean \|lift\| | jet speed (fraction of max) | diverged episodes |
|---|---|---|---|---|
| no control | 0.0% | 0.63 | 0.00 | 0 |
| lift feedback, best of 8 gains (−1) | 19.9% | **6.27** | 0.99 | 3.1% |
| shared jet policy, sampled actions | 19.7% | 0.59 | 0.67 | 0 |
| shared jet policy, greedy actions | **22.1%** | 0.56 | 0.76 | 0 |
| greedy policy's mean jet pattern, held constant | 19.3% | 0.56 | 0.75 | 0 |

Reading:

- The policy cuts drag by about a fifth and calms the wake: lift stops swinging (its standard deviation drops from
  about 0.6 to 0.2) and settles at a small steady offset of about 0.5. The animation shows the vortex street pushed
  downstream and weakened.
- **Most of the gain is a steady jet pattern.** Holding the policy's average command per jet constant keeps 19.3
  of its 22.1 points. On each side some jets blow and their neighbours suck; only the 100° jet varies much in time.
  Closed-loop reaction adds about 3 points.
- The tuned lift-feedback controller matches the drag number only by saturating the jets on one side, which makes
  the cylinder act as if it were spinning: ten times the lift, and 3% of its episodes break the solver.
- Jet momentum pushes the cylinder directly where a jet faces partly downstream (60° and 300°). A rough estimate of
  that share is 0.04 in drag coefficient, 1–2 of the 22 points.
- Rabault et al. report 8% with 2 small jets at Re 100. These jets are larger (up to half the inflow speed, 8 of
  them covering 160° of the surface), so the numbers are not comparable.

## Reynolds number

The policy observes the Reynolds number, and every training episode draws one of the configured levels. To test
whether training across Reynolds numbers helps, a second policy was trained on 7 levels from Re 60 to 180 with the
same budget (100 updates, 2M transitions, 31 min), and `vortexflow.reynolds_sweep` ran both on Reynolds numbers
neither was trained on (greedy, 8 flows × 2 episodes per value). The solver stayed stable at every value from
Re 40 to 200, with and without control.

| Re | uncontrolled Cd | trained on Re 80–120: drag reduction, mean \|Cl\| | trained on Re 60–180: drag reduction, mean \|Cl\| | Re 60–180, Re input hidden |
|---|---|---|---|---|
| 50 | 3.97 | 10.8%, 0.58 | 10.8%, 0.12 | 10.8% |
| 70 | 3.66 | 15.3%, 0.64 | 15.9%, 0.17 | 15.9% |
| 90 | 3.52 | 20.0%, 0.58 | 20.3%, 0.19 | 20.3% |
| 110 | 3.47 | 24.0%, 0.51 | 23.6%, 0.20 | 23.5% |
| 130 | 3.46 | 27.7%, 0.52 | 26.8%, 0.25 | 27.0% |
| 150 | 3.49 | 31.3%, 0.55 | 29.5%, 0.32 | 30.1% |
| 170 | 3.51 | 33.8%, 0.57 | 31.8%, 0.34 | 32.3% |
| 190 | 3.53 | 35.4%, 0.60 | 33.4%, 0.41 | 34.2% |
| 200 | 3.55 | 35.8%, 0.63 | 33.9%, 0.45 | 34.7% |

Reading:

- **The narrow policy already generalizes.** Trained only on Re 80–120, it works from Re 50 to 200 with no
  divergence, extrapolating more than 3× beyond its training range.
- **Wide-range training did not raise drag reduction.** It is equal up to Re 110 and 1–2 points lower above.
- **It did learn steadier control.** Its lift fluctuates 2–5× less: it suppresses vortex shedding instead of only
  pushing the wake. That matters where lift oscillation causes vibration.
- **Neither uses the Reynolds number.** Fixing the input at Re 100 changes the result by under 1 point. The
  velocity probes already show the flow state, so the input is redundant here.
- Drag reduction grows with Reynolds number because the jets are a fixed fraction of the inflow speed while viscous
  damping falls. At the high end 12 cells per diameter under-resolve the thinner shear layers, and real cylinder
  wakes turn 3D near Re 190, so treat Re above 150 as a stress test, not physics.

## What went wrong on the way

- **Two-relaxation-time collision blew up.** At this viscosity its second relaxation time is very long, so pressure
  waves were barely damped; plain BGK is stable.
- **Both channel ends fixed the density**, which trapped pressure waves; the inlet and outlet now use Guo's
  non-equilibrium extrapolation, and the inflow ramps up from rest during warm-up.
- **One-sided blowing made the cylinder act as if it were spinning**: lift grew until the solver broke. Jet speed
  was halved and the divergence guard added, so a policy that finds this trick is penalized instead of crashing.
- **Jets facing up- and downstream.** The first layout spread 8 jets evenly round the cylinder. The policy held
  nearly constant commands and blew hard from the front and rear jets, where blowing pushes on the cylinder
  directly; greedy play also broke the solver in 37% of episodes, and those intervals were left out of the drag
  average. The reported 24–33% drag reduction was not trustworthy, so the jets now sit on the top and bottom arcs
  (60–120° and 240–300°), blowing across the flow as in Rabault et al., and divergences are reported.

## Limitations

- 2D, laminar, trained on Reynolds 80–120 (and 60–180), 12 cells per diameter. Real applications are 3D and turbulent, which needs GPUs.
- The momentum-exchange force includes the jets' own momentum flux. With jets blowing across the flow the
  streamwise part is small but not zero (up to cos 60° = 0.5 of a jet's flux at the arc ends).
- One training run per Reynolds range, one seed each, on 4 CPU cores.
