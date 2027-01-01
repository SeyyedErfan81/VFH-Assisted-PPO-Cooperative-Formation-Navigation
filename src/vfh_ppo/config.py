from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    # Table 1
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .15
    entropy_coef: float = .01
    value_coef: float = .5
    actor_lr: float = 3e-4
    critic_lr: float = 1e-4
    horizon: int = 256
    epochs: int = 4
    batch_size: int = 256
    max_grad_norm: float = .5
    hidden: tuple = (128, 128)
    side: float = 3.
    sensor_range: float = 10.
    beams: int = 18
    tau: float = 1.
    alpha: float = 1.
    beta: float = .8
    kappa_v: float = .5
    kappa_w: float = .5

    # Reconstruction assumptions (not identified in paper)
    dt: float = .1
    vmax: float = 1.6
    wmax: float = 1.5
    amax: float = 2.
    safety_radius: float = .45
    goal_tolerance: float = 1.6
    max_steps: int = 1200
    kprogress: float = 10.
    kform_p: float = .05
    kform_h: float = .02
    ktime: float = .00005
    kcollide: float = 5.
    obstacle_jitter: float = .5
    radius_jitter: float = .25
    init_log_std: float = -.5
