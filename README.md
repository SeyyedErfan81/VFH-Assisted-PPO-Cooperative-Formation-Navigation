# VFH-Assisted Proximal Policy Optimization for Cooperative Formation Navigation

Research companion project maintained by **Seyyed Erfan Hosseini**.

This repository accompanies the paper on cooperative formation navigation using Vector Field Histogram (VFH) assistance and Proximal Policy Optimization (PPO).

## Download the complete project

**[VFH-PPO-Formation-Navigation.zip](VFH-PPO-Formation-Navigation.zip)** — verified archive containing 69 project files, including the paper, original figure assets, Python implementation, experiments, results, tests, and reproducibility documentation. Download and extract it to access the full folder structure.

## Implemented components

- Pure PPO and VFH-assisted PPO training implementations
- Multi-agent formation-navigation simulator with LiDAR sensing, unicycle dynamics and collision checking
- Three evaluation scenarios: static/dynamic obstacles, confinement, and formation exchange
- Configuration derived from the paper, with assumptions for unspecified parameters documented separately
- Experiment logging, model checkpoints, evaluation plots, and unit tests
- Original manuscript and figure files, reported results, and citation information

## Paper-reported results

| Method | Interaction steps to convergence |
|---|---:|
| Pure PPO | 2,457,600 |
| VFH-assisted PPO | 1,187,840 |

The reported reduction in interaction steps is approximately **51.7%** (paper, Section 6.4). These are the paper's original reported results, not independently reproduced convergence measurements.

## Getting started

Extract the archive, open the extracted project directory, and follow its comprehensive README.md for setup, training and evaluation. The archive also includes the results and reproduction notes.

## Reproducibility and attribution

The implementation is a newly developed reference reconstruction from the supplied paper, not the authors' original training code. Assumptions and the limitations of the short validation runs are documented inside the archive; newly generated tests and outputs are distinguished from the paper's original figures and results. Nine unit tests passed locally.

No software license is declared pending the repository owner's selection. Paper and figure rights remain with their respective holders.
