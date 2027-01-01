# VFH-Assisted Proximal Policy Optimization for Cooperative Formation Navigation

**Meysam Alizad · Seyyed Erfan Hosseini · Hadi Nobahari**

The 24th International Conference of Iranian Aerospace Society (AERO 2027)

This companion repository contains the paper, its supplied original figures, reported experimental outcomes, and a newly written Python reference implementation of the hybrid Vector Field Histogram (VFH) / parameter-shared Proximal Policy Optimization (PPO) navigation method. It models cooperative unicycle robots with frontal LiDAR in partially observable 2-D environments, with shared policy training and decentralized control.

> **Reproducibility status:** This code was reconstructed from the supplied equations and Table 1, not retrieved from the original training codebase. Original results below are transcribed from the paper; new smoke-test outcomes are separate. Missing settings are disclosed in [Reproduction notes](docs/REPRODUCTION.md).

## Paper and reported results

- [Paper (PDF)](paper/VFH-Assisted%20Proximal%20Policy%20Optimization%20for%20Cooperative%20Formation%20Navigation.pdf)
- [Complete Table 1 and observation parameters](results/paper_parameters.csv)
- [Original convergence totals (CSV)](results/paper_training_summary.csv)

| Method | Reported steps to convergence |
| --- | ---: |
| Pure PPO (self-exploration) | 2,457,600 |
| VFH-assisted PPO | 1,187,840 |
| Difference | 1,269,760 fewer (51.7%) |

Section 6.4 reports about 52% fewer interaction steps with comparable final performance. The following visualization redraws those reported totals; it is not a new experiment.

![Original reported convergence totals redrawn](results/reported_convergence.png)

### Scenario I — static and moving obstacles

Two static circles (3 m radius) form a narrow passage; a 2 m radius obstacle travels from (50, 30) to (10, 30) at 0.5 m/s.

![Paper Figure 1: coordinated avoidance](results/original_figures/Fig.%201.png)

| Approx. 45 s | Approx. 46 s |
|:---:|:---:|
| ![Supplied Figure 2 snapshot](results/original_figures/Fig.%202-1.png) | ![Supplied Figure 2 snapshot](results/original_figures/Fig.%202-2.png) |

The original snapshot set includes four PDFs; see [all seven source figures](results/original_figures/).

### Scenario II — static obstacle confinement

![Paper Figure 3: confinement escape](results/original_figures/Fig.%203.png)

### Scenario III — formation exchange

![Paper Figure 4: two formations exchange positions](results/original_figures/Fig.%204.png)

## Method

The observations include planar position (2), encoded heading (2), speed (1), relative goal (2), two formation neighbors (4), and normalized frontal LiDAR ranges (18): 29 features per agent. A shared Gaussian actor samples two bounded control channels. The critic estimates return. PPO uses GAE, the clipped surrogate, a value loss, and entropy regularization. In hybrid mode the VFH layer derives a local steering direction from polar occupancy and goal alignment before bounded learned corrections are applied.

| Table 1 setting | Value |
|---|---|
| Actor / critic hidden layers | 128, 128 (ReLU) |
| Discount / GAE | 0.99 / 0.95 |
| PPO clip | 0.15 |
| Entropy / value weight | 0.01 / 0.5 |
| Actor / critic learning rate | 0.0003 / 0.0001 |
| Rollout / minibatch / epochs | 256 / 256 / 4 |
| Adam gradient max norm | 0.5 |
| Formation side / sensor range | 3 m / 10 m |
| VFH decay / weights | 1.0 / (1.0, 0.8) |
| Hybrid weights | (0.5, 0.5) |

## Installation

Python 3.10+ and a CPU are sufficient; the implementation uses NumPy and Matplotlib, with no simulator, GPU or deep-learning-framework dependency.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Run experiments

Start with a short test:

```bash
vfh-train --mode hybrid --steps 512 --seed 42 --out runs/hybrid
vfh-train --mode pure --steps 512 --seed 42 --out runs/pure
vfh-evaluate --mode hybrid --scenario all --checkpoint runs/hybrid/policy.npz --out runs/hybrid-eval
```

For longer, matched comparisons:

```bash
python scripts/compare_modes.py --steps 25600 --seeds 42 43 44
```

The train CLI accepts `--scenario static_dynamic|confinement|exchange`, `--mode pure|hybrid`, `--seed`, `--steps`, and `--out`. The evaluation CLI can evaluate all three scenarios or just one. Omitting `--checkpoint` evaluates an **untrained** policy. For reproducible CPU performance, set `OPENBLAS_NUM_THREADS=1` before training.

Training produces `run.json`, `episodes.csv`, `updates.csv`, and `policy.npz`. Evaluation produces `metrics.json`, `trajectory.csv`, `obstacles.csv`, and `trajectory.png`. Both joint environment and agent-transition counts are recorded. Longer budgets are not guaranteed to match paper convergence; see the reproduction notes.

## Repository layout

```
src/vfh_ppo/           # simulator, VFH, PPO, training and evaluation
tests/                 # deterministic unit tests
scripts/               # paired experiments and original-results chart
paper/                 # supplied PDF and editable manuscript
results/
  original_figures/    # supplied vector PDFs and PNG renders
  paper_parameters.csv
  paper_training_summary.csv
  reported_convergence.png
  smoke/               # separately labeled new short-run example outputs
docs/REPRODUCTION.md   # assumptions, equation mapping, limitations
.github/workflows/     # continuous integration
```

## Citation

If you use the method or original figures/results, please cite the paper:

```bibtex
@inproceedings{alizad2027vfh,
  title={VFH-Assisted Proximal Policy Optimization for Cooperative Formation Navigation},
  author={Alizad, Meysam and Hosseini, Seyyed Erfan and Nobahari, Hadi},
  booktitle={The 24th International Conference of Iranian Aerospace Society},
  year={2027}
}
```

The paper acknowledges support from the Vice Presidency for Research and Technology of Sharif University of Technology under Grant No. AI4030451.

## Rights and scope

The paper and supplied original figures retain their original authorship and applicable publication rights. No open-source license is asserted without the authors' approval. This repository is a simulation research reference, not a validated controller for real robots or aircraft.
