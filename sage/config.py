from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, Tuple


@dataclass
class DynamicsConfig:
    dt: float = 0.05
    physics_substeps: int = 10
    a_max: float = 6.0
    d_bar: float = 0.4
    r_d: float = 0.15
    d_s: float = 0.5
    wind_std: float = 0.12
    wind_tau: float = 1.5
    gravity: float = 9.81
    cruise_altitude: float = 1.5
    sensing_range: float = 22.0
    obs_pos_noise: float = 0.02
    time_limit: float = 60.0


@dataclass
class NetworkConfig:
    comm_range: float = 6.0
    comm_beta: float = 1.5
    lambda_min: float = 0.5
    softmin_gap: float = 0.05
    softmin_sharpness: float = 20.0
    max_message_age: float = 2.0
    risk_activation: float = 8.0


@dataclass
class SafetyConfig:
    delta_est: float = 0.05
    delta_trk: float = 0.08
    tau_d: float = 0.02
    v_rel_max: float = 4.0
    alpha1: float = 2.0
    alpha2: float = 3.0
    kp: float = 6.0
    kv: float = 4.0
    w_diag: Tuple[float, float, float] = (1.0, 1.0, 1.5)
    lambda_c: float = 50.0
    lambda_obs_slack: float = 500.0
    m_min: float = 0.05
    m_ref: float = 0.5
    delta_max: float = 0.3
    t_max: float = 5.0
    eps0: float = 0.1
    b_ref: float = 1.0
    qp_eps: float = 1e-5
    qp_max_iter: int = 4000

    @property
    def delta_lat(self) -> float:
        return self.v_rel_max * self.tau_d


@dataclass
class EncoderConfig:
    num_layers: int = 3
    d_model: int = 128
    num_heads: int = 4
    d_head: int = 32
    memory_window: int = 8
    time_freqs: int = 8
    fourier_octaves: int = 6
    edge_dim: int = 64
    text_dim: int = 512
    sem_dim: int = 64
    ffn_mult: int = 2
    max_uav: int = 8
    max_obs: int = 6
    max_gate: int = 1
    max_zone: int = 2
    link_dropout: Tuple[float, float] = (0.0, 0.5)
    node_dropout: Tuple[float, float] = (0.0, 0.3)
    history_stride: int = 2
    homogeneous: bool = False
    typed_relations: bool = True
    edge_bias: bool = True
    edge_gate: bool = True
    fourier_edges: bool = True
    use_memory: bool = True
    lambda_token: bool = True
    formation_frame: bool = True


@dataclass
class ForecastConfig:
    num_modes: int = 3
    horizon: int = 30
    dt_f: float = 0.1
    sigma_f: float = 0.02
    hidden: int = 256


@dataclass
class CalibrationConfig:
    eps_ep: float = 0.05
    eps_floor: float = 0.02
    gamma: float = 0.005
    window: int = 500
    kappa_omega: float = 0.1
    q_max: float = 6.0
    q_init: float = 3.0
    num_groups: int = 4
    mode: str = "conformal"
    gaussian_q: float = 2.0
    extrapolation_span: int = 10


@dataclass
class PlannerConfig:
    horizon: int = 40
    dt_p: float = 0.1
    diffusion_steps: int = 100
    ddim_steps: int = 10
    warm_start_level: int = 40
    warm_start_steps: int = 4
    num_strategies: int = 8
    top_strategies: int = 3
    samples_per_strategy: int = 4
    p_uncond: float = 0.1
    cfg_weight: float = 1.5
    guidance_scale: float = 0.5
    guidance_jacobian: str = "dps"
    softplus_eta: float = 0.05
    lambda_cn: float = 0.5
    lambda_sm: float = 0.05
    num_quantiles: int = 32
    cvar_alpha: float = 0.1
    huber_kappa: float = 1.0
    hysteresis: float = 0.1
    trigger_ttv: float = 1.5
    trigger_period: float = 1.0
    stall_speed: float = 0.15
    stall_time: float = 1.0
    admm_rho: float = 1.0
    admm_tol: float = 1e-3
    admm_iters: int = 20
    denoiser_dim: int = 256
    denoiser_blocks: int = 6
    denoiser_heads: int = 8
    critic_layers: int = 3
    critic_heads: int = 4
    vq_commit: float = 0.25
    dead_code_steps: int = 2000
    use_warm_start: bool = True
    projection_backend: str = "clarabel"
    plan_scale: float = 5.0
    guidance_clip: float = 5.0
    cost_scale: float = 50.0


@dataclass
class TrainConfig:
    lr: float = 2e-4
    lr_stage3: float = 5e-5
    weight_decay: float = 1e-2
    batch_size: int = 64
    ema: float = 0.999
    grad_clip: float = 1.0
    lambda_vq: float = 1.0
    lambda_pi: float = 0.1
    lambda_fc: float = 0.5
    lambda_sem: float = 0.2
    lambda_q: float = 0.5
    stage1_iters: int = 120_000
    stage2_iters: int = 300_000
    stage2_freeze_encoder: int = 20_000
    stage2_unfreeze_lr_mult: float = 0.1
    stage3_rounds: int = 3
    stage3_iters: int = 40_000
    teacher_scenes: int = 60_000
    aggregation_scenes: int = 5_000
    calibration_scenes: int = 5_000
    plan_events_per_scene: int = 8
    mixed_precision: bool = False
    num_workers: int = 0
    seed: int = 0


@dataclass
class TeacherConfig:
    num_rollouts: int = 4096
    horizon_s: float = 4.0
    temperature: float = 0.5
    sigma_team: float = 1.2
    sigma_agent: float = 0.4
    w_goal: float = 1.0
    w_form: float = 6.0
    w_speed: float = 3.0
    w_effort: float = 0.02
    w_clear: float = 25.0
    clear_margin: float = 0.6
    cruise_speed: float = 1.6
    iterations: int = 1


@dataclass
class AblationConfig:
    """Switches that disable individual components of the method for the ablation studies."""

    region: str = "directional"
    semantic_increment: bool = True
    connectivity_row: bool = True
    trigger: str = "event"
    single_strategy: bool = False
    projection: bool = True
    barrier_guidance: bool = True
    selection: str = "cvar"
    warm_start: bool = True
    conformal: bool = True


@dataclass
class ShiftConfig:
    """Distribution shift injected into the obstacle population during an episode."""

    kind: str = "none"
    time: float = 20.0
    speed_scale: float = 1.5
    noise_scale: float = 2.0
    accel_noise: float = 0.0


@dataclass
class RobustnessConfig:
    """Mismatch between the assumed and the true platform and sensing model."""

    disturbance_scale: float = 1.0
    actuation_latency: float = 0.0
    obs_noise_scale: float = 1.0
    wind_scale: float = 1.0
    packet_loss: float = 0.0


@dataclass
class SAGEConfig:
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)

    @classmethod
    def tiny(cls) -> "SAGEConfig":
        cfg = cls()
        cfg.encoder.num_layers = 2
        cfg.encoder.d_model = 32
        cfg.encoder.num_heads = 2
        cfg.encoder.d_head = 16
        cfg.encoder.memory_window = 3
        cfg.encoder.time_freqs = 4
        cfg.encoder.edge_dim = 16
        cfg.encoder.text_dim = 64
        cfg.encoder.sem_dim = 16
        cfg.forecast.num_modes = 2
        cfg.forecast.horizon = 10
        cfg.forecast.hidden = 64
        cfg.calibration.window = 200
        cfg.planner.horizon = 20
        cfg.planner.diffusion_steps = 50
        cfg.planner.ddim_steps = 4
        cfg.planner.warm_start_level = 20
        cfg.planner.warm_start_steps = 2
        cfg.planner.num_strategies = 4
        cfg.planner.top_strategies = 2
        cfg.planner.samples_per_strategy = 2
        cfg.planner.num_quantiles = 8
        cfg.planner.denoiser_dim = 64
        cfg.planner.denoiser_blocks = 2
        cfg.planner.denoiser_heads = 4
        cfg.planner.critic_layers = 2
        cfg.planner.guidance_jacobian = "identity"
        cfg.train.batch_size = 8
        cfg.train.stage1_iters = 60
        cfg.train.stage2_iters = 80
        cfg.train.stage2_freeze_encoder = 20
        cfg.train.stage3_iters = 30
        cfg.train.stage3_rounds = 1
        cfg.train.teacher_scenes = 6
        cfg.train.aggregation_scenes = 2
        cfg.train.calibration_scenes = 3
        cfg.train.plan_events_per_scene = 6
        cfg.teacher.num_rollouts = 256
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SAGEConfig":
        cfg = cls()
        for f_ in fields(cfg):
            if f_.name in data:
                setattr(cfg, f_.name, _fill(getattr(cfg, f_.name), data[f_.name]))
        return cfg

    @classmethod
    def from_json(cls, path: str) -> "SAGEConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def copy(self) -> "SAGEConfig":
        return copy.deepcopy(self)


def _fill(obj: Any, data: Dict[str, Any]) -> Any:
    if not is_dataclass(obj):
        return data
    for f_ in fields(obj):
        if f_.name in data:
            cur = getattr(obj, f_.name)
            val = data[f_.name]
            if is_dataclass(cur):
                val = _fill(cur, val)
            elif isinstance(cur, tuple):
                val = tuple(val)
            setattr(obj, f_.name, val)
    return obj
