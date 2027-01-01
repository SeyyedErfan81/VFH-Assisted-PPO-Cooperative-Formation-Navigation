# Reproduction scope and modeling decisions

This repository is a newly written, executable reference implementation based on the submitted paper; it is **not the original author code**. Raw training logs, exact simulator settings, trained weights and original trajectory arrays were not supplied. The paper's original figures and numerical conclusions are preserved separately.

## Equation mapping

| Paper | Implementation |
|---|---|
| (1)–(3) unicycle dynamics and bounded commands | `env.py: FormationEnv.step` |
| (4)–(5) relative formation deviation | `formation_errors` |
| Section 3.1, 29-dimensional observation | `observe` |
| (6)–(10) scalar team reward | `step`, `terms` |
| (11)–(15) PPO/GAE | `ppo.py: PPO.update, gae` |
| (16)–(21) polar VFH | `lidar, vfh` |
| (22)–(24) hybrid commands | `step` |

The actor and value network use local observations and are shared across agents. Data is collected jointly, with a common reward per simulator transition (centralized training, local execution). The actor uses a Gaussian in unconstrained coordinates with tanh-squashed samples. PPO compares raw Gaussian log-probabilities for the same pre-squashed actions (the transform Jacobian cancels in the ratio); entropy regularization uses the underlying Gaussian entropy proxy. Critic output is linear. The clipped surrogate is **maximized**, i.e., its negative is minimized with the value loss. Time-limit bootstrapping is implemented without propagating GAE across a reset.

## Unspecified choices

- All Table 1 parameters are used; nonreported settings are in `config.py`: timestep 0.1 s, maximum speed 1.6 m/s, maximum angular speed 1.5 rad/s, acceleration 2 m/s², safety radius 0.45 m, goal tolerance 1.6 m, episode limit 1200 steps, reward coefficients, Gaussian initialization and randomization scales. These are engineering choices, **not claims about the original experiments**.
- Relative observations use world-frame displacements per the observation specification. Goal slots and fixed neighbor identities are used; heading differences are wrapped. LiDAR beams use sector centers, analytic ray/circle intersections and other agents' safety circles. No return at full range contributes zero density; a return contributes exp(-tau*d). Goal angle is converted to the robot frame, consistent with Section 4.1.
- The reward uses Eq. (7)'s distance-modulated progress, Eq. (8)'s sum of two formation-neighbor deviations, a time penalty proportional to the current step, and the negative fraction of agents violating the safety radius. Obstacle distance is measured to the surface; ally distance is measured to the ally safety-circle surface. Episodes end on a collision or when all agents are within their goal-slot tolerance; no additional terminal bonus.
- The hybrid control follows Eq. (24) literally, applying one tanh squash (avoiding a second squash), then physical clipping and acceleration limits. Consequently the commanded forward speed saturates at vmax in the hybrid mode: an ambiguity/limitation of the printed formula, not a proven safety shield. The steering direction from VFH is used directly as an angular command before clipping. There is no separate APF implementation because the paper's algorithm and equations do not define its contribution.
- Scenario I: obstacle radii, dynamic path and speed follow Section 6.1; static centers are estimated from Fig. 1. Other initialization/goal coordinates are approximated from figures. Scenario II: Section 6.2 says five obstacles but Fig. 3 visibly shows nine numbered circles, so the reference scene uses nine approximate centers and 3 m radii. Scenario III uses two independent groups of three with fixed neighbor sets and vertical slots estimated from Fig. 4, rather than assuming unreported precise initial triangle geometry.
- Training compares pure and hybrid controls from scratch with identical seeds; the text does not specify a guidance schedule or a precise convergence criterion. No claim is made that the reconstructed model reaches convergence at the reported step budgets.
- The paper does not define whether “interaction steps” count one joint step or one agent transition. New CSVs record both. The training command counts joint environment steps. For a strict comparison, obtain the authors' step-count convention first.

## Verification

Run the unit tests and short experiments in the README. Smoke tests are intentionally limited to 512 simulator steps and evaluations of 100 at most; their checkpoint weights and outputs are supplied only as examples of the pipeline. They are **not** trained research-quality policies, and unsuccessful episodes are retained. The paper's reported results are not recalculated from them.

For research-grade reproduction, run both modes across multiple matched seeds, specify a success-rate / collision-rate threshold before training, evaluate held-out randomized scenes and report uncertainty, hardware, software versions, joint steps and agent transitions. The paper provides no raw per-seed data, so confidence intervals or learning curves for its original experiments cannot be recovered honestly.
