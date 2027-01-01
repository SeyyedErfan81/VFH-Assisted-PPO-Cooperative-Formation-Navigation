# Smoke-test results (new experiments, not paper results)

Each mode was trained for only 512 joint environment steps on randomized Scenario I, seed 42. Each checkpoint was evaluated deterministically for up to 100 steps (10 simulated seconds) per scenario. The purpose is to verify that the reconstruction runs, trains, saves/loads, evaluates and produces plots. These short runs are not expected to complete the mission; no claim about convergence or effectiveness is made.

See [summary.csv](summary.csv) and the per-mode folders for checkpoint, training logs, evaluation trajectory/obstacle logs, plots and metrics. Unsuccessful or collision-terminated episodes have not been omitted.
