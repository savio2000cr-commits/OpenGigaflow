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

- 2D, laminar, Reynolds 80–120, 12 cells per diameter. Real applications are 3D and turbulent, which needs GPUs.
- The momentum-exchange force includes the jets' own momentum flux. With jets blowing across the flow the
  streamwise part is small but not zero (up to cos 60° = 0.5 of a jet's flux at the arc ends).
- One training run with one seed on 4 CPU cores.
