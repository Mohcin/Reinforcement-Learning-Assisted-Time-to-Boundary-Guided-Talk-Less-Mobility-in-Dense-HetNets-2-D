# -*- coding: utf-8 -*-
"""
handover2D_V3_no_matched_ddqn.py  --  2-D square-grid simulator for
"RL-assisted Time-To-Boundary guided talk-less mobility with selective DAPS".

Reviewer-focused revision of V2. Same TTB / selective DAPS / tabular Q-learning
framework and nominal parameters. No protocol conformance claim.
DAPS_ON reserves a candidate for DAPS-assisted HO; physical dual-active time is
limited to the HO interruption proxy, not continuous link selection.
Reviewer-focused experiments (see --help):
  - Matched rule-only controller and adapted external baselines, including DDQN-DAPS.
  - Retrained TTB, queue-state, queue-reward, DAPS and safeguard ablations.
  - Common per-cell and per-packet traces within each evaluation scenario.
  - Separate measurement and signalling counts; normalized energy proxy.
  - Raw per-seed results, descriptive statistics, paired inference and CIs.
  - Frozen-policy speed/load, scenario, threshold and radio sensitivity;
    independent training repeats, reward retraining and Pareto analysis.

The nominal V2 DAPS interruption proxy is retained. Optional source-service
continuity is evaluated separately. No claim of 3GPP protocol conformance,
physical energy savings, or exact reproduction of the cited DDQN paper.

Quick test: python handover2D_V3_no_matched_ddqn.py --quick --out out_quick
Main paper evaluation: python handover2D_V3_no_matched_ddqn.py --tune_a3 --tune_rule --run_ablation --eval_runs 30 --out out_main
Full reviewer experiments: python handover2D_V3_no_matched_ddqn.py --all_reviews --eval_runs 30 --sweep_runs 30 --out out_review
"""
from __future__ import annotations

import argparse, csv, json, math, os, hashlib, platform
from dataclasses import asdict
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None
try:
    from scipy import stats as sps
except Exception:  # pragma: no cover
    sps = None

TRAFFIC = ["video", "voice", "data"]
PRIO = {"video": 0, "voice": 1, "data": 2}
ACTIONS = ["IDLE", "MEASURE", "DAPS_ON", "FORCE_HO"]
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))

EXTERNAL = ["Baseline_A3_Periodic", "Baseline_A3_Event", "Optimized_A3_Event",
            "Always_DAPS_A3", "Predictive_HO", "DDQN_DAPS", "Conditional_HO_A3", "A3_Matched_Lockout"]
SAME_INPUT = ["Rule_Tuned"]
PROPOSED = ["OURS_RL_QTAB"]
MAIN = EXTERNAL + SAME_INPUT + PROPOSED
ABL = ["Abl_No_RL_Rule", "Abl_Rules_MeasureAlways", "Abl_RL_Only", "Abl_No_TTB", "Abl_No_DAPS",
       "Abl_No_TalkLess", "Abl_No_Safety", "Abl_No_QueueRisk", "Abl_No_QueueReward",
       "Abl_No_QueueAwareness", "Abl_No_TTB_Gating", "Abl_TTB_Rules_No_DAPS", "Abl_No_HO_Confirm", "Abl_No_HO_Lockout"]

# ---------------------------------------------------------------- signalling table
# name: (total messages, Uu (air-interface) messages). Procedure mapping is a MODEL
# ASSUMPTION following 3GPP procedure names (TS 38.331 RRC, TS 38.423 XnAP,
# TS 38.413 NGAP); authors must verify counts against their reference release.
MSG_TABLE = {
    "keepalive":          (1, 1),  # abstraction of periodic UL activity (no single RRC procedure)
    "MeasurementReport":  (1, 1),  # RRC MeasurementReport
    "MobilityRequest": (1,1), # local proposal + measurement snapshot, abstract UL message
    "HO_execution":       (8, 2),  # Xn HandoverRequest/Ack, SNStatusTransfer, UEContextRelease (4 Xn);
                                   # RRCReconfiguration + Complete (2 Uu); PathSwitchRequest/Ack (2 NG)
    "DAPS_activation":    (2, 0),  # candidate reservation proxy: Xn request/ack, no active UE stack
    "DAPS_cancel":        (2, 0),  # abstract cancellation of preparation
    "HO_execution_DAPS": (6, 2),  # remaining HO messages, reservation counted separately
    "DAPS_release":       (2, 2),  # RRCReconfiguration(release source) + Complete
    "CHO_preparation":    (4, 2),  # HandoverRequest/Ack + RRCReconfiguration(condReconfig)+Complete
    "CHO_execution":      (5, 1),  # remaining completion and core/Xn messages (proxy)
    "CHO_cancel":         (2, 2),  # configuration removal proxy
    "RLF_reestablish":    (5, 5),  # RRCReestablishmentRequest/Reestablishment/Complete + RRCReconfiguration/Complete
}


# ---------------------------------------------------------------- configuration
@dataclass
class RuleParams:
    far_ttb: float = 1.6
    measure_sinr: float = 8.0
    daps_ttb: float = 1.2
    daps_sinr: float = 4.0
    daps_queue_sinr: float = 6.0
    ho_ttb: float = 0.65
    ho_margin: float = 0.5
    ho_sinr: float = -1.0
    ho_ttb_weak: float = 1.2
    hol_risk_ms: float = 120.0
    occ_risk: float = 0.80


@dataclass
class Cfg:
    # simulation
    sim_time_s: float = 600.0
    tick_s: float = 0.01
    seed: int = 1
    speed_mps: float = 12.0
    # geometry: (2G+1)x(2G+1) grid, bounded with reflecting edges
    grid_half: int = 2
    isd_m: float = 500.0
    # mobility
    drift_sigma: float = 0.08          # rad / sqrt(s) heading drift
    turn_rate_per_s: float = 0.010
    turn_sigma_rad: float = 0.9
    turn_scale: float = 1.0            # stress knob (rate and angle multiplier)
    boundary_turn_boost: float = 12.0
    boundary_zone_m: float = 45.0
    # radio
    tx_power_dbm: float = 43.0
    noise_dbm: float = -100.0
    pl_exp: float = 3.2
    shadow_sigma: float = 4.2
    shadow_ar: float = 0.9             # per-second AR(1) coefficient (stationary sd = shadow_sigma)
    fading_sigma: float = 2.8
    meas_sigma: float = 1.9
    blockage_prob_per_s: float = 0.014
    blockage_mean_s: float = 0.75
    blockage_atten_db: float = 18.0
    sinr_outage_db: float = -8.0
    sinr_rlf_db: float = -2.2          # gamma_RLF
    t310_s: float = 0.50
    n310: int = 2
    n311: int = 2
    rlm_period_s: float = 0.04
    a3_hysteresis_db: float = 0.5
    filter_alpha: float = 0.5
    candidate_hysteresis_db: float = 1.0
    report_change_db: float = 3.0
    reference_pl_db: float = 43.3  # illustrative 3.5 GHz free-space 1 m reference, not TR 38.901
    interference_activity: float = 0.60
    reest_s: float = 0.35
    i_factor_single: float = 0.60
    i_factor_daps: float = 0.25
    # traffic
    bandwidth_hz: float = 5e6
    base_mbps: Tuple[float, float, float] = (1.0, 0.35, 0.8)
    load_scale: float = 1.45
    burst_on: float = 0.02
    burst_off: float = 0.05
    burst_mult: float = 3.2
    pkt_bits: Tuple[int, int, int] = (12000, 4000, 9000)
    queue_max_bits: int = 2_200_000
    base_proc_ms: Tuple[float, float, float] = (0.35, 0.45, 0.55)
    proc_jit_ms: Tuple[float, float, float] = (0.25, 0.35, 0.50)
    loss_mult: Tuple[float, float, float] = (0.85, 1.0, 1.25)
    base_latency_ms: float = 5.5
    # energy constants. UNIT: EU = normalized energy unit, 1 EU = one connected-mode idle
    # tick (10 ms). Not calibrated to a platform; see --energy_sens.
    e_idle_tick: float = 1.0
    e_meas: float = 6.0        # one neighbour-measurement occasion (RF retune + L1/L3 processing)
    e_prepared_tick: float = 0.0  # reservation signalling charged separately; no active RF stack
    e_daps_tick: float = 7.5   # extra energy per tick of dual-active operation
    e_keepalive: float = 0.8
    e_uu_msg: float = 3.0      # per air-interface message (UE+gNB)
    e_net_msg: float = 1.5     # per Xn/NG message
    e_ho: float = 6.0
    e_rlf: float = 15.0
    e_rl_compute: float = 0.03
    # handover / protocol
    a3_offset_db: float = 2.5
    ttt_s: float = 0.16
    opt_a3_offset_db: float = 2.0
    opt_ttt_s: float = 0.16
    min_dwell_s: float = 0.75
    pp_window_s: float = 3.5
    meas_period_s: float = 0.04        # neighbour measurement occasion period (all schemes)
    meas_stale_s: float = 0.50
    periodic_report_s: float = 0.04    # Baseline_A3_Periodic (set 0.01 to mimic per-tick reporting)
    report_interval_s: float = 0.48    # event-triggered A3 re-report interval
    meas_gap_prob: float = 0.07
    ho_int_s: float = 0.06
    daps_ho_int_s: float = 0.03
    daps_period_s: float = 0.15
    daps_gap_frac: float = 0.33
    floor_idle: float = 0.0015
    floor_daps: float = 0.0025
    floor_int: float = 0.006
    outage_capacity_factor: float = 0.15
    gap_capacity_factor: float = 0.55
    per_amplitude: float = 0.085
    per_slope: float = 2.2
    # Optional source-service continuity sensitivity; nominal V2 interruption model retained.
    daps_source_service_fraction: float = 0.0
    ho_fail_prob: float = 0.010
    # predictive HO baseline
    pred_horizon_s: float = 0.5
    pred_offset_db: float = 2.0
    pred_ttt_s: float = 0.08
    pred_window: int = 8
    # conditional HO baseline
    cho_prepare_ttb_s: float = 1.6
    cho_execute_ttb_s: float = 0.9
    cho_margin_db: float = 0.75
    cho_sinr_db: float = 2.0
    # proposed framework safeguards (shared by RL and rule controllers)
    mask_far_ttb_s: float = 1.6
    mask_daps_ttb_s: float = 1.2
    mask_hol_ms: float = 120.0
    mask_occ: float = 0.80
    safety_ttb_s: float = 2.0
    safety_sinr_db: float = 6.0
    safety_occ: float = 0.72
    safety_queue_sinr_db: float = 8.0
    lockout_s: float = 12.0
    confirm_ticks: int = 5
    daps_timer_action_s: float = 0.55
    daps_cooldown_action_s: float = 0.45
    daps_timer_safety_s: float = 0.95
    daps_cooldown_safety_s: float = 0.25
    rule_default: RuleParams = field(default_factory=RuleParams)
    rule_tuned: RuleParams = field(default_factory=RuleParams)
    # RL
    q_alpha: float = 0.10
    q_gamma: float = 0.98
    rl_override_margin: float = 0.20
    prior_mix0: float = 0.65
    prior_mix1: float = 0.10
    daps_target_frac: float = 0.045
    daps_target_slack: float = 0.015
    reward_scale: Dict[str, float] = field(default_factory=lambda: {"delay": 1.0, "loss": 1.0, "energy": 1.0, "ho": 1.0})
    # DDQN baseline
    ddqn_period_ticks: int = 1


# ---------------------------------------------------------------- scheme flags
@dataclass(frozen=True)
class Flags:
    framework: bool = False
    learn: bool = False
    use_prior: bool = True
    ttb: bool = True
    daps: bool = True
    safety: bool = True
    talkless: bool = True
    queue: bool = True
    queue_reward: bool = True
    ttb_gate: bool = True
    lockout: bool = True
    confirm: bool = True
    mask: bool = True


FLAGS = {
    "OURS_RL_QTAB": Flags(True, True),
    "Rule_Tuned": Flags(True, False),
    "Abl_No_RL_Rule": Flags(True, False),
    "Abl_Rules_MeasureAlways": Flags(True, False, talkless=False),
    "Abl_RL_Only": Flags(True, True, use_prior=False, safety=False, mask=False, lockout=False, confirm=False),
    "Abl_No_TTB": Flags(True, True, ttb=False, ttb_gate=False),
    "Abl_No_TTB_Gating": Flags(True, True, ttb_gate=False),
    "Abl_No_DAPS": Flags(True, True, daps=False),
    "Abl_TTB_Rules_No_DAPS": Flags(True, False, daps=False),
    "Abl_No_TalkLess": Flags(True, True, talkless=False),
    "Abl_No_Safety": Flags(True, True, safety=False),
    "Abl_No_QueueRisk": Flags(True, True, queue=False),
    "Abl_No_QueueReward": Flags(True, True, queue_reward=False),
    "Abl_No_QueueAwareness": Flags(True, True, queue=False, queue_reward=False),
    "Abl_No_HO_Confirm": Flags(True, True, confirm=False),
    "Abl_No_HO_Lockout": Flags(True, True, lockout=False),
}


def flags_for(s: str) -> Flags:
    return FLAGS.get(s, Flags())


def is_q_learner(s: str) -> bool:
    return flags_for(s).framework and flags_for(s).learn


def uses_model(s: str) -> bool:
    return is_q_learner(s) or s == "DDQN_DAPS"


def stable_offset(s: str) -> int:
    return int(sum((i + 1) * ord(c) for i, c in enumerate(s)) % 10000)


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def maybe_tqdm(it, desc, on, leave=True):
    return tqdm(it, desc=desc, ncols=100, leave=leave) if (on and tqdm is not None) else it


# ---------------------------------------------------------------- exogenous trace
@dataclass
class ExoTrace:
    seed: int
    n: int
    n_sec: int
    start_xy: Tuple[float, float]
    start_theta: float
    u_turn: list
    turn_z: list
    drift_z: list
    u_blk: list
    blk_dur: list
    fade_s: list
    fade_n: list
    ns_s: list
    ns_n: list
    gap_u: list
    hofail_u: list
    shadow: list
    arr: Dict[str, list]
    trajectory: Any
    powers: Any
    measured: Any
    sinr_grid: Any
    blocked_cells: Any
    packet_u: Dict[str, Any]
    packet_j: Dict[str, Any]

    @staticmethod
    def create(seed: int, cfg: Cfg) -> "ExoTrace":
        rng = np.random.default_rng(seed)
        n = int(cfg.sim_time_s / cfg.tick_s)
        n_sec = int(math.ceil(cfg.sim_time_s)) + 3
        ncell = (2 * cfg.grid_half + 1) ** 2
        arr = {}
        for ci, c in enumerate(TRAFFIC):
            u = rng.random(n).tolist()
            lam = np.empty(n)
            on = False
            base = cfg.base_mbps[ci] * cfg.load_scale * 1e6 * cfg.tick_s / cfg.pkt_bits[ci]
            for i in range(n):
                if on:
                    if u[i] < cfg.burst_off:
                        on = False
                elif u[i] < cfg.burst_on:
                    on = True
                lam[i] = base * (cfg.burst_mult if on else 1.0)
            arr[c] = rng.poisson(lam).tolist()
        a = cfg.shadow_ar
        sh = np.empty((n_sec, ncell))
        sh[0] = rng.normal(0, cfg.shadow_sigma, ncell)
        for k in range(1, n_sec):
            sh[k] = a * sh[k - 1] + math.sqrt(1 - a * a) * rng.normal(0, cfg.shadow_sigma, ncell)
        half = 0.8 * cfg.isd_m
        trace = ExoTrace(
            seed=seed, n=n, n_sec=n_sec,
            start_xy=(float(rng.uniform(-half, half)), float(rng.uniform(-half, half))),
            start_theta=float(rng.uniform(0, 2 * math.pi)),
            u_turn=rng.random(n).tolist(), turn_z=rng.normal(0, 1, n).tolist(), drift_z=rng.normal(0, 1, n).tolist(),
            u_blk=rng.random(n).tolist(), blk_dur=np.maximum(0.2, rng.exponential(cfg.blockage_mean_s, n)).tolist(),
            fade_s=rng.normal(0, cfg.fading_sigma, n).tolist(), fade_n=rng.normal(0, cfg.fading_sigma, n).tolist(),
            ns_s=rng.normal(0, cfg.meas_sigma, n).tolist(), ns_n=rng.normal(0, cfg.meas_sigma, n).tolist(),
            gap_u=rng.random(n).tolist(), hofail_u=rng.random(n).tolist(),
            shadow=sh.tolist(), arr=arr, trajectory=None, powers=None, measured=None, sinr_grid=None,
            blocked_cells=None, packet_u={}, packet_j={})
        # Exogenous environment indexed by absolute tick and physical cell, not serving role.
        D, G, dt = cfg.isd_m, cfg.grid_half, cfg.tick_s
        extent = (G + 0.5) * D
        xy = np.empty((n, 3), dtype=np.float64)
        x, y = trace.start_xy; th = trace.start_theta
        for i in range(n):
            xy[i] = x, y, th
            # Distance to fixed internal grid boundaries, independent of association.
            bx = min(abs(x - (k + .5)*D) for k in range(-G, G)) if G else math.inf
            by = min(abs(y - (k + .5)*D) for k in range(-G, G)) if G else math.inf
            boost = cfg.boundary_turn_boost if min(bx, by) < cfg.boundary_zone_m else 1.0
            th += trace.drift_z[i] * cfg.drift_sigma * math.sqrt(dt)
            if trace.u_turn[i] < cfg.turn_rate_per_s * cfg.turn_scale * boost * dt:
                th += trace.turn_z[i] * cfg.turn_sigma_rad * cfg.turn_scale
            x += cfg.speed_mps * math.cos(th) * dt; y += cfg.speed_mps * math.sin(th) * dt
            if abs(x) > extent: x = math.copysign(2*extent-abs(x), x); th = math.pi-th
            if abs(y) > extent: y = math.copysign(2*extent-abs(y), y); th = -th
        centers = np.array([(i*D,j*D) for i in range(-G,G+1) for j in range(-G,G+1)])
        dist = np.maximum(np.linalg.norm(xy[:,None,:2]-centers[None,:,:],axis=2),1.)
        rr = np.random.default_rng(seed + 8675309)
        blocked = np.zeros((n,ncell),dtype=bool)
        starts = rr.random((n,ncell)) < cfg.blockage_prob_per_s*dt
        for i,k in zip(*np.nonzero(starts)):
            dur = max(1, math.ceil(max(.2,rr.exponential(cfg.blockage_mean_s))/dt))
            blocked[i:min(n,i+dur),k] = True
        sec = np.minimum((np.arange(n)*dt).astype(int),n_sec-1)
        powers = cfg.tx_power_dbm-cfg.reference_pl_db-10*cfg.pl_exp*np.log10(dist)+sh[sec]+rr.normal(0,cfg.fading_sigma,(n,ncell))-cfg.blockage_atten_db*blocked
        trace.trajectory = xy
        trace.powers = powers.astype(np.float32)
        lin = 10.**(trace.powers.astype(np.float64)/10.)
        trace.sinr_grid=(10*np.log10(lin/(10**(cfg.noise_dbm/10)+cfg.interference_activity*np.maximum(0.,lin.sum(axis=1,keepdims=True)-lin)))).astype(np.float32)
        trace.measured = (powers+rr.normal(0,cfg.meas_sigma,(n,ncell))).astype(np.float32)
        trace.blocked_cells = blocked
        for c in TRAFFIC:
            count = sum(arr[c]); trace.packet_u[c] = rr.random(count); trace.packet_j[c] = rr.exponential(1.,count)
        return trace


# ---------------------------------------------------------------- radio
def rsrp(d, cfg, sh, fade, blocked):
    r = cfg.tx_power_dbm - cfg.reference_pl_db - 10.0 * cfg.pl_exp * math.log10(max(d, 1.0)) + sh + fade
    return r - cfg.blockage_atten_db if blocked else r


def sinr_db(s_dbm, i_dbm, cfg, daps):
    n = 10 ** (cfg.noise_dbm / 10)
    s = 10 ** (s_dbm / 10)
    i = 10 ** (i_dbm / 10)
    # DAPS does not alter propagation or interference. Legacy helper for diagnostics.
    return 10 * math.log10(s / (n + cfg.i_factor_single*i + 1e-30))


def first_ttb(x,y,ux,uy,v,si,sj,D,G):
    """Earliest internal serving-region face; outside association => immediate risk."""
    cx,cy = si*D,sj*D
    if abs(x-cx)>D/2+1e-9 or abs(y-cy)>D/2+1e-9:
        return 0.,0.
    if v <= 1e-9: return 99., math.inf
    ds=[]
    for di,dj in DIRS:
        dot=di*ux+dj*uy
        if dot>1e-12 and -G<=si+di<=G and -G<=sj+dj<=G:
            ds.append(max(0.,((cx+di*D/2-x)*di+(cy+dj*D/2-y)*dj)/dot))
    db=min(ds,default=math.inf)
    return min(99.,db/v), db


def select_measured_target(values, serving_idx, previous_idx=None, hysteresis_db=1.0):
    scores = np.asarray(values).copy()
    scores[serving_idx] = -np.inf
    best = int(np.argmax(scores))
    if previous_idx is not None and previous_idx != serving_idx and scores[previous_idx] >= scores[best]-hysteresis_db:
        return int(previous_idx)
    return best


def se_bpshz(g):
    g = clamp(g, -12.0, 25.0)
    return 0.1 + 5.2 / (1 + math.exp(-(g - 2.0) / 3.5))


def p_fail_from_sinr(g, floor, cfg):
    x = clamp(cfg.per_slope * (g + 1.0) / 3.0, -100., 100.)
    return clamp(floor + cfg.per_amplitude / (1 + math.exp(x)), 0.0, 0.28)


# ---------------------------------------------------------------- queue
class PQ:
    def __init__(self, cfg: Cfg, rng, trace=None):
        self.cfg, self.rng, self.trace = cfg, rng, trace
        self.delivered_bits = 0
        self.completed = {c:0 for c in TRAFFIC}
        self.q = {c: deque() for c in TRAFFIC}
        self.bits = 0
        self.arrivals = {c: 0 for c in TRAFFIC}
        self.qdrops = {c: 0 for c in TRAFFIC}
        self.rloss = {c: 0 for c in TRAFFIC}
        self.delays = {c: [] for c in TRAFFIC}

    def enqueue(self, ci, t):
        c = TRAFFIC[ci]
        b = self.cfg.pkt_bits[ci]
        self.arrivals[c] += 1
        if self.bits + b > self.cfg.queue_max_bits:
            self.qdrops[c] += 1
            return
        self.q[c].append([t, b, self.arrivals[c]-1])
        self.bits += b

    def hol_ms(self, t):
        for c in TRAFFIC:
            if self.q[c]:
                return (t - self.q[c][0][0]) * 1000.0
        return 0.0

    def occ(self):
        return self.bits / self.cfg.queue_max_bits

    def serve(self, t, cap_bits, cap_bps, p_fail):
        cfg = self.cfg
        served = 0
        if cap_bits <= 0:
            return 0
        for ci, c in enumerate(TRAFFIC):
            qq = self.q[c]
            while qq and cap_bits > 0:
                pkt = qq[0]
                if pkt[1] <= cap_bits:
                    qq.popleft()
                    cap_bits -= pkt[1]
                    served += pkt[1]
                    self.bits -= pkt[1]
                    tx_ms = served / max(1e-9, cap_bps) * 1000.0
                    d = ((t - pkt[0]) * 1000.0 + cfg.base_latency_ms + cfg.base_proc_ms[ci]
                         + (self.trace.packet_j[c][pkt[2]]*cfg.proc_jit_ms[ci] if self.trace is not None else self.rng.exponential(cfg.proc_jit_ms[ci])) + tx_ms)
                    if (self.trace.packet_u[c][pkt[2]] if self.trace is not None else self.rng.random()) < clamp(p_fail * cfg.loss_mult[ci], 0, 0.4):
                        self.rloss[c] += 1
                    else:
                        self.delays[c].append(d)
                        self.delivered_bits += cfg.pkt_bits[ci]
                        self.completed[c] += 1
                else:
                    pkt[1] -= cap_bits
                    served += cap_bits
                    self.bits -= cap_bits
                    cap_bits = 0
        return served


# ---------------------------------------------------------------- Q-learning
class QAgent:
    margin_bins = (-3.0, 0.0, 2.0, 4.0)
    sinr_bins = (-5.0, 0.0, 5.0, 10.0)
    ttb_bins = (0.5, 1.0, 1.6, 2.5)
    hol_bins = (30.0, 80.0, 120.0)
    occ_bins = (0.40, 0.70, 0.85)
    toc_bins = (0.75, 3.0, 12.0)
    bd_bins = (18.,45.,120.)

    def __init__(self, cfg: Cfg, eps_decay_episodes: int = 160):
        self.cfg = cfg
        self.Q: Dict[tuple, np.ndarray] = {}
        self.visits: Counter = Counter()
        self.eval_visits: Counter = Counter()
        self.episode = 0
        self.eps0, self.eps1, self.eps_decay = 0.8, 0.06, max(10, eps_decay_episodes)

    @staticmethod
    def _bin(x, bins):
        for k, b in enumerate(bins):
            if x <= b:
                return k
        return len(bins)

    def max_states(self):
        return ((len(self.margin_bins) + 1) * (len(self.sinr_bins) + 1) * (len(self.ttb_bins) + 1)
                * (len(self.hol_bins) + 1) * (len(self.occ_bins) + 1) * (len(self.toc_bins) + 1) * 2 * 2 * (len(self.bd_bins)+1))

    def state(self, margin, sinr, ttb, hol, occ, toc, daps, direction=0, bd=999.):
        b = self._bin
        return (b(margin, self.margin_bins), b(sinr, self.sinr_bins), b(ttb, self.ttb_bins),
                b(hol, self.hol_bins), b(occ, self.occ_bins), b(toc, self.toc_bins), int(daps), int(direction), b(bd,self.bd_bins))

    def q(self, s):
        v = self.Q.get(s)
        if v is None:
            v = np.zeros(4, dtype=np.float32)
            self.Q[s] = v
        return v

    def eps(self):
        f = clamp(self.episode / self.eps_decay, 0, 1)
        return self.eps0 * (1 - f) + self.eps1 * f

    def act(self, s, mask, rng):
        feas = np.where(mask > 0.5)[0]
        if len(feas) == 0:
            return 0
        if rng.random() < self.eps():
            return int(rng.choice(feas))
        qv = self.q(s).copy()
        qv[mask < 0.5] = -1e9
        return int(np.argmax(qv))

    def greedy(self, s, mask):
        qv = self.Q.get(s, np.zeros(4,dtype=np.float32)).copy()
        qv[mask < 0.5] = -1e9
        return int(np.argmax(qv)), qv

    def update(self, s, a, r, s2=None, mask2=None, steps=1):
        r = clamp(r, -60.0, 60.0)
        target = r
        if s2 is not None:
            q2 = self.q(s2).copy()
            q2[mask2 < 0.5] = -1e9
            target += self.cfg.q_gamma**steps * float(np.max(q2))
        q = self.q(s)
        q[a] += self.cfg.q_alpha * (target - q[a])
        self.visits[s] += 1

    def stats(self):
        mx = self.max_states()
        tr = set(k for k, v in self.visits.items() if v > 0)
        ev_total = sum(self.eval_visits.values())
        unseen = sum(v for k, v in self.eval_visits.items() if k not in tr)
        return {"max_possible_states": mx, "visited_states_training": len(tr),
                "state_coverage_pct": 100.0 * len(tr) / mx,
                "dense_qtable_kb_float32": mx * 4 * 4 / 1024.0,
                 "allocated_states": len(self.Q), "allocated_q_values": 4 * len(self.Q),
                 "allocated_array_bytes": sum(v.nbytes for v in self.Q.values()),
                 "bin_edges": {k: list(getattr(self,k+"_bins")) for k in ("margin","sinr","ttb","hol","occ","toc","bd")},
                "eval_distinct_states": len(self.eval_visits),
                "eval_unseen_state_visit_fraction_pct": 100.0 * unseen / max(1, ev_total)}


# ---------------------------------------------------------------- Double DQN (numpy)
class DDQN:
    def __init__(self, n_in, n_act, seed, hidden=64, lr=1e-3, gamma=0.97, buf=30000, batch=64):
        self.rng = np.random.default_rng(seed)
        self.n_in, self.n_act, self.lr, self.gamma, self.batch = n_in, n_act, lr, gamma, batch
        sz = [(n_in, hidden), (hidden, hidden), (hidden, n_act)]
        self.p = {}
        for i, (a, b) in enumerate(sz, 1):
            self.p[f"W{i}"] = self.rng.normal(0, math.sqrt(2 / a), (a, b)).astype(np.float32)
            self.p[f"b{i}"] = np.zeros(b, dtype=np.float32)
        self.tp = {k: v.copy() for k, v in self.p.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0
        self.S = np.zeros((buf, n_in), np.float32)
        self.S2 = np.zeros((buf, n_in), np.float32)
        self.A = np.zeros(buf, np.int64)
        self.R = np.zeros(buf, np.float32)
        self.done = np.zeros(buf, np.float32)
        self.steps=np.ones(buf,np.float32)
        self.next_masks=np.ones((buf,n_act),dtype=bool)
        self.cap, self.n, self.ptr = buf, 0, 0
        self.episode, self.eps_decay = 0, 100

    @staticmethod
    def _fwd(p, x):
        h1 = np.maximum(0, x @ p["W1"] + p["b1"])
        h2 = np.maximum(0, h1 @ p["W2"] + p["b2"])
        return h1, h2, h2 @ p["W3"] + p["b3"]

    def qvals(self, x):
        return self._fwd(self.p, np.asarray(x, np.float32)[None, :])[2][0]

    def eps(self):
        return 0.8 * (1 - clamp(self.episode / self.eps_decay, 0, 1)) + 0.05 * clamp(self.episode / self.eps_decay, 0, 1)

    def act(self, x, train):
        if train and self.rng.random() < self.eps():
            return int(self.rng.integers(self.n_act))
        return int(np.argmax(self.qvals(x)))

    def store(self, s, a, r, s2, done=False, steps=1, mask2=None):
        i = self.ptr
        self.S[i], self.A[i], self.R[i], self.S2[i] = s, a, clamp(r, -60, 60) / 10.0, s2
        self.done[i] = float(done)
        self.steps[i]=steps
        self.next_masks[i] = True if mask2 is None else np.asarray(mask2)>0.5
        self.ptr = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def train_step(self):
        if self.n < 500:
            return
        idx = self.rng.integers(0, self.n, self.batch)
        s, a, r, s2 = self.S[idx], self.A[idx], self.R[idx], self.S2[idx]
        h1, h2, out = self._fwd(self.p, s)
        online = self._fwd(self.p, s2)[2]
        a_star = np.argmax(np.where(self.next_masks[idx],online,-1e9),axis=1)
        q_t = self._fwd(self.tp, s2)[2][np.arange(self.batch), a_star]  # target evaluates
        y = r + self.gamma**self.steps[idx] * (1-self.done[idx]) * q_t
        d = np.zeros_like(out)
        err = np.clip(out[np.arange(self.batch), a] - y, -1.0, 1.0)     # Huber gradient
        d[np.arange(self.batch), a] = err / self.batch
        g = {}
        g["W3"], g["b3"] = h2.T @ d, d.sum(0)
        dh2 = (d @ self.p["W3"].T) * (h2 > 0)
        g["W2"], g["b2"] = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ self.p["W2"].T) * (h1 > 0)
        g["W1"], g["b1"] = s.T @ dh1, dh1.sum(0)
        self.step += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.step)
            vh = self.v[k] / (1 - 0.999 ** self.step)
            self.p[k] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
            self.tp[k] += 0.01 * (self.p[k] - self.tp[k])


# ---------------------------------------------------------------- metrics
def msg(met, name, k=1):
    tot, uu = MSG_TABLE[name]
    met.msgs[name] += k
    if name == "keepalive":
        met.cnt_keepalive += k
    else:
        met.cnt_uu += uu * k
        met.cnt_net += (tot - uu) * k


@dataclass
class Metrics:
    msgs: Counter = field(default_factory=Counter)
    cnt_uu: int = 0
    cnt_net: int = 0
    cnt_keepalive: int = 0
    ticks: int = 0
    ho: int = 0
    rlf: int = 0
    ho_log: list = field(default_factory=list)
    delivered_bits: int = 0
    busy_ticks: int = 0
    meas_requests: int = 0
    meas_occasions: int = 0
    daps_ticks: int = 0
    daps_overlap_service_bits: int = 0
    daps_acts: int = 0
    rl_decisions: int = 0
    compute_decisions: int = 0
    tx_bits: int = 0
    daps_prepared_ticks: int = 0
    ho_attempts: int = 0
    recovery_scans: int = 0
    emergency_decisions: int = 0
    daps_successes: int = 0
    ho_failures: int = 0
    trajectory_sha256: str = ""
    rl_override: int = 0
    prior_used: int = 0
    override_after_safety: int = 0
    override_measurements: int = 0
    override_daps_preparations: int = 0
    override_ho_attempts: int = 0
    safety_acts: int = 0
    act_counts: Counter = field(default_factory=Counter)
    q: Any = None


def energy_components(cnt: Dict[str, float], cfg: Cfg, sc: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    sc = sc or {}
    return {
        "idle": cnt["ticks"] * cfg.e_idle_tick,
        "measurement": cnt["meas"] * cfg.e_meas * sc.get("meas", 1.0),
        "signalling": (cnt["uu"] * cfg.e_uu_msg + cnt["net"] * cfg.e_net_msg) * sc.get("msg", 1.0),
        "keepalive": cnt["keepalive"] * cfg.e_keepalive * sc.get("keepalive", 1.0),
        "daps": (cnt["daps_ticks"] * cfg.e_daps_tick + cnt.get("prepared_ticks",0)*cfg.e_prepared_tick) * sc.get("daps", 1.0),
        "handover": cnt["ho"] * cfg.e_ho,
        "rlf_reestablishment": cnt["rlf"] * cfg.e_rlf,
        "rl_compute": cnt["rl_dec"] * cfg.e_rl_compute,
    }


def pingpong_count(ho_log, window):
    n, last_t, last_from, last_to = 0, -1e9, None, None
    for (t, frm, to) in ho_log:
        if frm is not None and last_from is not None and frm == last_to and to == last_from and (t - last_t) < window:
            n += 1
        last_t, last_from, last_to = t, frm, to
    return n


def run_summary(cfg: Cfg, met: Metrics) -> Dict[str, float]:
    s: Dict[str, float] = {}
    T = met.ticks * cfg.tick_s
    q = met.q
    for c in TRAFFIC:
        d = np.asarray(q.delays[c], dtype=float)
        arr = max(1, q.arrivals[c])
        s[f"mean_delay_ms_{c}"] = float(d.mean()) if d.size else float("nan")
        s[f"p95_delay_ms_{c}"] = float(np.percentile(d, 95)) if d.size else float("nan")
        s[f"jitter_ms_{c}"] = float(d.std()) if d.size else float("nan")
        s[f"delivered_packets_{c}"] = q.completed[c]
        s[f"pending_packets_{c}"] = len(q.q[c])
        s[f"no_delivery_{c}"] = int(q.arrivals[c] > 0 and q.completed[c] == 0)
        s[f"delivery_ratio_pct_{c}"] = 100.0*q.completed[c]/arr
        s[f"loss_rate_pct_{c}"] = 100.0 * (q.qdrops[c] + q.rloss[c]) / arr
    s["handover_rate_per_min"] = met.ho / (T / 60.0)
    s["pingpong_rate_pct"] = 100.0 * pingpong_count(met.ho_log, cfg.pp_window_s) / max(1, met.ho)
    for window in (10, 15, 20):
        s[f"pingpong_rate_pct_w{window}s"] = 100.0 * pingpong_count(met.ho_log, window) / max(1, met.ho)
    s["rlf_rate_per_min"] = met.rlf / (T / 60.0)
    s["signalling_msgs_per_s"] = sum(met.msgs[k] * MSG_TABLE[k][0] for k in met.msgs) / T
    s["uu_msgs_per_s"] = sum(met.msgs[k] * MSG_TABLE[k][1] for k in met.msgs) / T
    s["tx_throughput_mbps"] = met.tx_bits / T / 1e6
    s["ho_attempts"] = met.ho_attempts
    s["ho_failures"] = met.ho_failures
    s["recovery_scans"] = met.recovery_scans
    s["emergency_decisions"] = met.emergency_decisions
    s["daps_ho_attempts"] = met.msgs["HO_execution_DAPS"]
    s["daps_ho_successes"] = met.daps_successes
    s["daps_preparations"] = met.msgs["DAPS_activation"]
    s["daps_cancellations"] = met.msgs["DAPS_cancel"]
    s["daps_prepared_fraction"] = met.daps_prepared_ticks / max(1,met.ticks)
    s["avg_throughput_mbps"] = met.delivered_bits / T / 1e6
    s["utilization"] = met.busy_ticks / max(1, met.ticks)
    s["measurement_occasions_per_s"] = met.meas_occasions / T
    s["daps_active_fraction"] = met.daps_ticks / max(1, met.ticks)
    s["daps_overlap_service_bits"] = met.daps_overlap_service_bits
    s["daps_activations_per_min"] = met.daps_acts / (T / 60.0)
    s["rl_override_rate_pct"] = 100.0 * met.rl_override / max(1, met.rl_decisions)
    s["override_after_safety_pct"] = 100.0 * met.override_after_safety / max(1, met.rl_decisions)
    s["override_measurement_occasions"] = met.override_measurements
    s["override_daps_preparations"] = met.override_daps_preparations
    s["override_ho_attempts"] = met.override_ho_attempts
    s["prior_use_rate_pct"] = 100.0 * met.prior_used / max(1, met.rl_decisions)
    s["safety_activations_per_min"] = met.safety_acts / (T / 60.0)
    mb = met.delivered_bits / 1e6
    cnt = {"ticks": met.ticks, "meas": met.meas_occasions, "uu": met.cnt_uu, "net": met.cnt_net,
           "keepalive": met.cnt_keepalive, "daps_ticks": met.daps_ticks, "prepared_ticks": met.daps_prepared_ticks, "ho": met.ho_attempts, "rlf": met.rlf,
           "rl_dec": met.compute_decisions}
    for k, v in cnt.items():
        s[f"cnt_{k}"] = float(v)
    s["cnt_delivered_mbit"] = mb
    comps = energy_components(cnt, cfg)
    for k, v in comps.items():
        s[f"en_{k}_per_mbit"] = v / mb if mb > 0 else float("nan")
    s["energy_per_mbit"] = sum(comps.values()) / mb if mb > 0 else float("nan")
    s["zero_goodput"] = int(mb == 0)
    for k in MSG_TABLE:
        s[f"msg_{k}_per_s"] = met.msgs[k] * MSG_TABLE[k][0] / T
        s[f"event_{k}_per_s"] = met.msgs[k] / T
    for a in ACTIONS:
        s[f"act_{a}_pct"] = 100.0 * met.act_counts[a] / max(1, met.rl_decisions)
    return s


KEY_METRICS = ([f"{m}_{c}" for m in ["mean_delay_ms", "p95_delay_ms", "jitter_ms", "loss_rate_pct"] for c in TRAFFIC]
               + ["handover_rate_per_min", "pingpong_rate_pct", "rlf_rate_per_min", "signalling_msgs_per_s",
                  "avg_throughput_mbps", "utilization", "energy_per_mbit"])  # 19 metrics
HIGHER_BETTER = ("avg_throughput_mbps",)


# ---------------------------------------------------------------- rule policy
def rule_action(ttb, sinr, margin, hol, occ, toc, rp: RuleParams, cfg: Cfg, ttb_enabled=True):
    qos = (hol > rp.hol_risk_ms) or (occ > rp.occ_risk)
    if toc > cfg.min_dwell_s:
        if ((not ttb_enabled or ttb < rp.ho_ttb) and margin > rp.ho_margin) or (sinr < rp.ho_sinr and (not ttb_enabled or ttb < rp.ho_ttb_weak)):
            return 3
    if ((not ttb_enabled or ttb < rp.daps_ttb) and sinr < rp.daps_sinr) or (qos and sinr < rp.daps_queue_sinr):
        return 2
    if (ttb_enabled and ttb < rp.far_ttb) or qos or sinr < rp.measure_sinr:
        return 1
    return 0


# ---------------------------------------------------------------- episode
def run_episode(cfg: Cfg, scheme: str, trace: ExoTrace, model=None, train: bool = False) -> Tuple[Metrics, float]:
    fl = flags_for(scheme)
    agent: Optional[QAgent] = model if is_q_learner(scheme) else None
    ddqn: Optional[DDQN] = model if scheme == "DDQN_DAPS" else None
    tick, n = cfg.tick_s, trace.n
    D, G = cfg.isd_m, cfg.grid_half
    W = 2 * G + 1
    extent = (G + 0.5) * D
    rule = cfg.rule_tuned if (scheme in ("Rule_Tuned", "Abl_TTB_Rules_No_DAPS", "Abl_Rules_MeasureAlways") or is_q_learner(scheme)) else cfg.rule_default
    q = PQ(cfg, np.random.default_rng(trace.seed + 123457), trace)
    pol_rng = np.random.default_rng(trace.seed + 991337 + stable_offset(scheme))
    met = Metrics()
    met.q = q
    met.trajectory_sha256 = hashlib.sha256(trace.trajectory.tobytes()).hexdigest()

    x, y = trace.start_xy
    th = trace.start_theta
    v = cfg.speed_mps

    def nearest(px, py):
        return (int(clamp(round(px / D), -G, G)), int(clamp(round(py / D), -G, G)))

    # Serving cell is explicit state; nearest initialization and measured RLF recovery.
    serving = nearest(x, y)
    last_ho_t, last_ho_event = 0.0, -1e9
    daps_on, daps_timer, daps_cd = False, 0.0, 0.0
    persistent_daps = scheme == "Always_DAPS_A3"  # DAPS selected for every HO, not permanent connectivity
    prepared_target = None
    overlap_left = 0.0
    overlap_source = None
    nout = nin = 0
    t310_left = None
    a3_target = streak_target = None
    filter_s = filter_n = None
    filter_serv = filter_nb = None
    pred_target = None
    interrupt_left, reest_left, low_acc = 0.0, 0.0, 0.0
    blocked, blk_left = False, 0.0
    held_nb, held_id, held_t = 0.0, None, -1e9
    last_meas_t, last_report_t = -1e9, -1e9
    scan_filter = None
    last_report_target, last_report_margin = None, -99.
    a3_timer, streak, cho_prepared, cho_target = 0.0, 0, False, None
    marg_hist: deque = deque(maxlen=cfg.pred_window)
    hol_ewma, hol_var = 0.0, 0.0
    total_reward = 0.0
    prev = None            # (state, action, reward) for tabular update
    dd_prev, dd_acc, dd_ho, dd_act = None, 0.0, False, 0
    dd_steps=0
    always_meas = (not fl.framework) and scheme != "DDQN_DAPS" or scheme == "DDQN_DAPS" or (fl.framework and not fl.talkless)
    ho_ok_streak_dir = 0

    def reset_association():
        nonlocal held_id, held_t, a3_timer, streak, cho_prepared, cho_target, a3_target, streak_target
        nonlocal daps_on, daps_timer, prepared_target, t310_left, nout, nin, filter_s, filter_n, filter_serv, filter_nb
        nonlocal scan_filter, last_report_target, last_report_margin
        held_id, held_t = None, -1e9
        if cho_prepared: msg(met,"CHO_cancel")
        a3_timer, streak, cho_prepared, cho_target = 0.,0,False,None
        a3_target = streak_target = None
        if daps_on: msg(met,"DAPS_cancel")
        daps_on, daps_timer, prepared_target = False,0.,None
        t310_left, nout, nin = None,0,0
        filter_s = filter_n = filter_serv = filter_nb = None
        marg_hist.clear()
        scan_filter = None
        last_report_target,last_report_margin=None,-99.

    def cell_idx(cell): return (cell[0]+G)*W+cell[1]+G
    def idx_cell(k): return (int(k)//W-G,int(k)%W-G)
    def recover_cell():
        # Common measured cell-search, with scan energy counted.
        met.recovery_scans+=1; met.meas_occasions+=1
        return idx_cell(np.argmax(trace.measured[i]))

    def do_handover(target, t, use_daps):
        nonlocal serving, last_ho_t, last_ho_event, interrupt_left, reest_left, overlap_left
        nonlocal daps_on, prepared_target, cho_prepared, overlap_source
        if target == serving: return
        met.ho_attempts += 1
        prev_cell = serving
        if use_daps and not daps_on:
            met.daps_acts += 1; msg(met,"DAPS_activation")
        msg(met,"HO_execution_DAPS" if use_daps else ("CHO_execution" if cho_prepared else "HO_execution"))
        last_ho_event = t
        interrupt_left = cfg.daps_ho_int_s if use_daps else cfg.ho_int_s
        if use_daps:
            overlap_left = cfg.daps_ho_int_s
            overlap_source = prev_cell
        failed = trace.hofail_u[i] < cfg.ho_fail_prob
        # No instantaneous target SINR gain. DAPS failure can fall back to usable source.
        if failed:
            met.ho_failures += 1
            if not (use_daps and sinr >= cfg.sinr_rlf_db):
                met.rlf += 1; met.ho_log.append((t,None,None)); msg(met,"RLF_reestablish"); reest_left = cfg.reest_s
                serving = recover_cell()
        else:
            met.ho += 1; met.ho_log.append((t,prev_cell,target)); serving = target
            if use_daps: met.daps_successes+=1
        last_ho_t = t
        # Prepared configuration consumed by execution, not cancelled.
        daps_on = False; prepared_target = None
        cho_prepared = False
        reset_association()

    for i in range(n):
        t = i * tick
        x,y,th = trace.trajectory[i]
        sec = min(int(t), trace.n_sec - 1)
        met.ticks += 1
        start_qd = [q.qdrops[c] for c in TRAFFIC]
        start_rl = [q.rloss[c] for c in TRAFFIC]
        start_delivered = q.delivered_bits
        start_meas = met.meas_occasions
        start_preps = met.daps_acts
        learning_override = False
        start_uu,start_net,start_keep,start_ho,start_rlf,start_compute=met.cnt_uu,met.cnt_net,met.cnt_keepalive,met.ho_attempts,met.rlf,met.compute_decisions
        if i>0 and i%max(1,round(.5/tick))==0: msg(met,"keepalive")
        for ci, c in enumerate(TRAFFIC):
            for _ in range(trace.arr[c][i]):
                q.enqueue(ci, t)
        # Timers and association are updated before constructing an observation.
        if overlap_left > 0:
            overlap_left = max(0.,overlap_left-tick)
            if overlap_left <= 1e-9: overlap_left=0.; overlap_source=None; msg(met,"DAPS_release")
        if daps_on:
            daps_timer -= tick
            if daps_timer <= 1e-9:
                daps_on=False; prepared_target=None; msg(met,"DAPS_cancel")
        if not daps_on: daps_cd=max(0.,daps_cd-tick)
        interrupt_left=max(0.,interrupt_left-tick)
        reest_left=max(0.,reest_left-tick)
        # Physical cell indexing and common per-cell fading/noise/blockage.
        si,sj=serving; cx,cy=si*D,sj*D
        ux,uy=math.cos(th),math.sin(th)
        ttb,db=first_ttb(x,y,ux,uy,v,si,sj,D,G)
        nb_cell=held_id if held_id is not None and held_id!=serving else min(((si+di,sj+dj) for di,dj in DIRS if -G<=si+di<=G and -G<=sj+dj<=G),key=lambda c:(x-c[0]*D)**2+(y-c[1]*D)**2)
        ni,nj=nb_cell
        bd=db  # same forward distance used by TTB, state and boundary reward
        sk=(si+G)*W+sj+G; nk=(ni+G)*W+nj+G
        powers=trace.powers[i]
        sinr=float(trace.sinr_grid[i,sk])
        blocked=bool(trace.blocked_cells[i,sk])
        serv_meas=float(trace.measured[i,sk]); nb_rsrp=float(powers[nk])
        toc=t-last_ho_t
        # T310-like abstraction: sampled lower-layer indications, not PHY RLM conformance.
        if reest_left<=1e-9 and interrupt_left<=1e-9 and i%max(1,round(cfg.rlm_period_s/tick))==0:
            if sinr<cfg.sinr_rlf_db:
                nout+=1; nin=0
                if nout>=cfg.n310 and t310_left is None: t310_left=cfg.t310_s
            else:
                nin+=1; nout=0
                if nin>=cfg.n311: t310_left=None
        if t310_left is not None and reest_left<=1e-9:
            t310_left-=tick
            if t310_left<=1e-9:
                met.rlf+=1; met.ho_log.append((t,None,None)); msg(met,"RLF_reestablish"); reest_left=cfg.reest_s
                serving=recover_cell(); last_ho_t=t; reset_association()
                # No controller decisions while re-establishing; serve zero this tick.

        hol = q.hol_ms(t)
        occ = q.occ()
        hol_e = hol if fl.queue else 0.0
        occ_e = occ if fl.queue else 0.0
        ttb_e = ttb if fl.ttb else 10.0
        bd_e = db if fl.ttb else 999.0
        direction = int((ni-si)*ux+(nj-sj)*uy>0)
        direction_e = direction if fl.ttb else 0

        measured_now = False
        meas_gap = False

        def perform_measure():
            nonlocal held_nb, held_id, held_t, last_meas_t, measured_now, meas_gap, scan_filter, nb_cell
            nonlocal fresh, margin, direction, direction_e, daps_on, prepared_target, streak, streak_target
            raw=trace.measured[i]
            scan_filter=raw.copy() if scan_filter is None or t-last_meas_t>cfg.meas_stale_s else cfg.filter_alpha*raw+(1-cfg.filter_alpha)*scan_filter
            k=select_measured_target(scan_filter,sk,cell_idx(held_id) if held_id is not None else None,cfg.candidate_hysteresis_db)
            nb_cell=idx_cell(k)
            held_nb,held_id,held_t=float(scan_filter[k]),nb_cell,t
            last_meas_t=t; measured_now=True; met.meas_occasions+=1
            meas_gap=trace.gap_u[i]<cfg.meas_gap_prob
            fresh,margin=True,held_nb-float(scan_filter[sk])
            direction=int((nb_cell[0]-si)*ux+(nb_cell[1]-sj)*uy>0)
            direction_e=direction if fl.ttb else 0
            if daps_on and prepared_target!=nb_cell:
                daps_on=False; prepared_target=None; msg(met,"DAPS_cancel")
            if streak_target!=nb_cell: streak=0; streak_target=nb_cell

        def local_report(request=False,risk=False):
            nonlocal last_report_t,last_report_target,last_report_margin
            changed=last_report_target!=nb_cell or abs(margin-last_report_margin)>=cfg.report_change_db
            if request or (measured_now and fresh and risk and changed and t-last_report_t>=cfg.report_interval_s-1e-12):
                msg(met,"MobilityRequest" if request else "MeasurementReport")
                last_report_t,last_report_target,last_report_margin=t,nb_cell,margin

        filter_s=serv_meas if filter_serv!=serving or filter_s is None else cfg.filter_alpha*serv_meas+(1-cfg.filter_alpha)*filter_s
        filter_serv=serving; serv_meas=filter_s
        fresh=(held_id==nb_cell) and ((t-held_t)<=cfg.meas_stale_s)
        margin=(held_nb-float(scan_filter[sk])) if fresh and scan_filter is not None else -6.0
        due=(t-last_meas_t)>=cfg.meas_period_s-1e-12
        if always_meas and reest_left<=1e-9 and interrupt_left<=1e-9:
            met.meas_requests+=1
            if due: perform_measure()

        ho_raw = False      # raw HO request of the controller (for reward)
        ho_req = False
        action = 0
        safety_opened = False
        req_daps_action = False
        use_daps_ho = daps_on

        # ------------------------------------------------ scheme policies
        decision_available = reest_left<=1e-9 and interrupt_left<=1e-9
        if not decision_available:
            pass
        elif scheme in ("Baseline_A3_Periodic", "Baseline_A3_Event", "Optimized_A3_Event", "Always_DAPS_A3", "A3_Matched_Lockout"):
            if scheme in ("Optimized_A3_Event", "Always_DAPS_A3", "A3_Matched_Lockout"):
                off, ttt = cfg.opt_a3_offset_db, cfg.opt_ttt_s
            else:
                off, ttt = cfg.a3_offset_db, cfg.ttt_s
            if scheme == "Baseline_A3_Periodic":
                if measured_now and (t - last_report_t) >= cfg.periodic_report_s - 1e-12:
                    msg(met, "MeasurementReport"); last_report_t = t
            if a3_target != nb_cell: a3_timer=0.; a3_target=nb_cell
            lock_ok = scheme != "A3_Matched_Lockout" or t-last_ho_event>=cfg.lockout_s or (t310_left is not None and sinr<cfg.sinr_rlf_db and fresh and margin>cfg.a3_hysteresis_db)
            if fresh and margin > off+cfg.a3_hysteresis_db and toc > cfg.min_dwell_s and lock_ok:
                a3_timer += tick
                if a3_timer >= ttt:
                    ho_req = True
                    if scheme != "Baseline_A3_Periodic":
                        msg(met, "MeasurementReport"); last_report_t = t
            else:
                a3_timer = 0.0
        elif scheme == "Predictive_HO":
            if pred_target != nb_cell: marg_hist.clear(); a3_timer=0.; pred_target=nb_cell
            if measured_now and fresh:
                marg_hist.append((t, margin))
            pm = margin
            if len(marg_hist) >= 4:
                ts = np.array([p[0] for p in marg_hist]); ms = np.array([p[1] for p in marg_hist])
                tc = ts - ts.mean()
                slope = float((tc * (ms - ms.mean())).sum() / max(1e-9, (tc * tc).sum()))
                pm = margin + slope * cfg.pred_horizon_s
            if fresh and pm > cfg.pred_offset_db and margin > 0.0 and toc > cfg.min_dwell_s:
                a3_timer += tick
                if a3_timer >= cfg.pred_ttt_s:
                    ho_req = True
                    if (t - last_report_t) >= cfg.report_interval_s:
                        msg(met, "MeasurementReport"); last_report_t = t
            else:
                a3_timer = 0.0
        elif scheme == "Conditional_HO_A3":
            # Single-candidate CHO abstraction: prepare using A3-like lower threshold,
            # retain the candidate and execute only after a stronger A3 condition/TTT.
            if cho_prepared and (cho_target != nb_cell or not fresh or margin < -cfg.a3_hysteresis_db):
                msg(met,"CHO_cancel"); cho_prepared=False; cho_target=None; a3_timer=0.
            if not cho_prepared and fresh and margin>cfg.cho_margin_db+cfg.a3_hysteresis_db:
                cho_prepared=True; cho_target=nb_cell; a3_timer=0.
                msg(met,"MeasurementReport"); msg(met,"CHO_preparation")
            if cho_prepared and fresh and cho_target==nb_cell and toc>cfg.min_dwell_s:
                if margin>cfg.a3_offset_db+cfg.a3_hysteresis_db:
                    a3_timer+=tick; ho_req=a3_timer>=cfg.ttt_s
                else: a3_timer=0.
        elif scheme == "DDQN_DAPS":
            if i % cfg.ddqn_period_ticks == 0:
                obs = np.array([clamp(margin, -10, 10) / 10, clamp(sinr, -15, 30) / 20, min(ttb, 5.0) / 3,
                                min(hol, 300) / 150, occ, min(toc, 12.0) / 12, float(daps_on), float(direction), min(db, 200) / 100],
                               dtype=np.float32)
                if train and dd_prev is not None:
                    ddqn.store(dd_prev[0], dd_prev[1], dd_acc, obs,steps=dd_steps)
                    if i % 40 == 0:
                        ddqn.train_step()
                dd_acc = 0.0; dd_steps=0
                dd_act = ddqn.act(obs, train)
                dd_prev = (obs, dd_act)
                dd_ho = dd_act == 2
                met.compute_decisions += 1
                if dd_act == 1 and not daps_on and daps_cd <= 0 and fresh and margin>0 and toc>=cfg.min_dwell_s:
                    local_report(request=True)
                    daps_on, daps_timer, daps_cd = True, cfg.daps_timer_action_s, cfg.daps_cooldown_action_s
                    prepared_target = nb_cell
                    met.daps_acts += 1; msg(met, "DAPS_activation")
            ho_raw = dd_ho
            ho_req = dd_ho and fresh and margin > 0 and toc > cfg.min_dwell_s
            action = dd_act
            req_daps_action = dd_act == 1
            local_report(risk=fresh and margin>cfg.a3_offset_db and sinr<cfg.safety_sinr_db)
        else:
            # ---------- framework: rule / RL proposal + shared safeguards
            def build_mask(ttb_, hol_, occ_, toc_, margin_, sinr_, emergency_ok):
                m = np.ones(4, dtype=np.float32)
                qos_ = (hol_ > cfg.mask_hol_ms or occ_ > cfg.mask_occ) if fl.queue else False
                if toc_ < cfg.min_dwell_s or not fresh or margin_ <= 0:
                    m[3] = 0.0
                if fl.mask:
                    if fl.ttb_gate and fl.talkless and ttb_ > cfg.mask_far_ttb_s and not qos_ and sinr_ >= cfg.safety_sinr_db:
                        m[1] = m[2] = 0.0
                    if fl.ttb_gate and not (ttb_ < cfg.mask_daps_ttb_s or qos_):
                        m[2] = 0.0
                if fl.lockout and (t - last_ho_event) < cfg.lockout_s:
                    m[3] = 0.0
                if emergency_ok and toc_ >= cfg.min_dwell_s and fresh and margin_ > 0:
                    m[3] = 1.0
                if not fl.daps or daps_on or daps_cd>0 or toc_<cfg.min_dwell_s or (fl.lockout and t-last_ho_event<cfg.lockout_s and not emergency_ok) or (fresh and margin_<=0):
                    m[2] = 0.0
                return m

            emergency = fl.safety and t310_left is not None and sinr<cfg.sinr_rlf_db and fresh and margin>cfg.a3_hysteresis_db
            mask = build_mask(ttb_e, hol_e, occ_e, toc, margin, sinr, emergency)
            prior = rule_action(ttb_e, sinr, margin, hol_e, occ_e, toc, rule, cfg, fl.ttb_gate)
            if mask[prior] < 0.5:
                feas = np.where(mask > 0.5)[0]
                prior = 1 if (prior == 3 or (prior == 2 and not fl.daps)) and mask[1] > .5 else (int(feas[0]) if len(feas) else 0)
            met.rl_decisions += 1
            if agent is not None:
                met.compute_decisions += 1
                s = agent.state(margin, sinr, ttb_e, hol_e, occ_e, toc, int(daps_on),direction_e,bd_e)
                if train and prev is not None:
                    agent.update(prev[0], prev[1], prev[2], s, mask,prev[3])
                if train:
                    rl_a = agent.act(s, mask, pol_rng)
                    mixp = cfg.prior_mix0 * (1 - clamp(agent.episode / max(1, agent.eps_decay), 0, 1)) \
                        + cfg.prior_mix1 * clamp(agent.episode / max(1, agent.eps_decay), 0, 1)
                    if fl.use_prior and pol_rng.random() < mixp:
                        action = prior; met.prior_used += 1
                    else:
                        action = rl_a
                        if action != prior: met.rl_override += 1
                else:
                    agent.eval_visits[s] += 1
                    rl_a, qv = agent.greedy(s, mask)
                    if not fl.use_prior:
                        action = rl_a
                        if action != prior: met.rl_override += 1
                    elif rl_a != prior and qv[rl_a] >= qv[prior] + cfg.rl_override_margin:
                        action = rl_a; met.rl_override += 1
                    else:
                        action = prior; met.prior_used += 1
            else:
                action = prior
            # Learn the requested action; safety is part of the environment response.
            selected_action = action
            if emergency and mask[3]>.5:
                action=3; met.emergency_decisions+=1
            learning_override = agent is not None and not emergency and action != prior
            if learning_override: met.override_after_safety += 1
            met.act_counts[ACTIONS[action]] += 1
            ho_raw = action == 3
            req_daps_action = action == 2 and fl.daps
            observed_target=nb_cell
            if action in (1,2,3) or daps_on or not fl.talkless or (fl.safety and t310_left is not None):
                met.meas_requests+=1
                if not always_meas and due: perform_measure()
            if nb_cell!=observed_target: ho_raw=False
            emergency=fl.safety and t310_left is not None and sinr<cfg.sinr_rlf_db and fresh and margin>cfg.a3_hysteresis_db
            lock_ok=not fl.lockout or t-last_ho_event>=cfg.lockout_s or emergency
            candidate_ok=fresh and margin>0 and toc>=cfg.min_dwell_s and lock_ok
            rb=fl.ttb_gate and ttb_e<cfg.safety_ttb_s and sinr<cfg.safety_sinr_db
            rq=occ_e>cfg.safety_occ and sinr<cfg.safety_queue_sinr_db
            safety_risk=fl.safety and (rb or rq or emergency)
            if fl.daps and not daps_on and daps_cd<=0 and candidate_ok and (req_daps_action or safety_risk):
                local_report(request=True)
                prepared_target=nb_cell; safety_opened=bool(safety_risk and not req_daps_action); daps_on=True
                daps_timer=cfg.daps_timer_safety_s if safety_opened else cfg.daps_timer_action_s
                daps_cd=cfg.daps_cooldown_safety_s if safety_opened else cfg.daps_cooldown_action_s
                if safety_opened: met.safety_acts+=1
                met.daps_acts+=1; msg(met,"DAPS_activation")
            if streak_target!=nb_cell: streak=0; streak_target=nb_cell
            if ho_raw and candidate_ok: streak+=1
            else: streak=0
            ho_req=ho_raw and candidate_ok and (streak>=cfg.confirm_ticks or not fl.confirm)
            local_report(risk=fresh and margin>cfg.a3_offset_db and (rb or rq or emergency))

        if ho_req and fresh and margin>0 and toc>=cfg.min_dwell_s and reest_left<=1e-9 and interrupt_left<=1e-9:
            if fl.framework or scheme=="DDQN_DAPS": local_report(request=True)
            do_handover(nb_cell,t,(daps_on and prepared_target==nb_cell) or persistent_daps)
            if scheme=="DDQN_DAPS": dd_ho=False

        if learning_override:
            met.override_measurements += met.meas_occasions - start_meas
            met.override_daps_preparations += int(req_daps_action and met.daps_acts > start_preps)
            met.override_ho_attempts += met.ho_attempts - start_ho

        # ------------------------------------------------ capacity & service
        daps_eff = overlap_left > 1e-9
        if daps_on: met.daps_prepared_ticks+=1
        if daps_eff: met.daps_ticks+=1
        cap_bits,cap_bps=0,1e-9
        service_sinr = sinr
        service_fraction = 1.0 if interrupt_left<=1e-9 else 0.0
        if daps_eff and overlap_source is not None and interrupt_left>1e-9:
            # Optional make-before-break sensitivity: source carries a fraction of
            # its own rate while target access proceeds. No SINR boost or duplication.
            service_fraction = cfg.daps_source_service_fraction
            service_sinr = float(trace.sinr_grid[i, cell_idx(overlap_source)])
        if reest_left<=1e-9 and service_fraction>0:
            cap_bps=se_bpshz(service_sinr)*cfg.bandwidth_hz*service_fraction
            if service_sinr<cfg.sinr_outage_db: cap_bps*=cfg.outage_capacity_factor
            if meas_gap: cap_bps*=cfg.gap_capacity_factor
            cap_bits=int(cap_bps*tick)
        pf=p_fail_from_sinr(service_sinr,cfg.floor_idle,cfg)
        served=q.serve(t,cap_bits,cap_bps,pf)
        met.tx_bits+=served
        if daps_eff: met.daps_overlap_service_bits += served
        delivered=q.delivered_bits-start_delivered
        met.delivered_bits+=delivered
        if served>0: met.busy_ticks+=1

        # ------------------------------------------------ reward (learners)
        if train and (agent is not None or ddqn is not None):
            rs = cfg.reward_scale
            dq = [max(0, q.qdrops[c] - start_qd[k]) for k, c in enumerate(TRAFFIC)]
            dr = [max(0, q.rloss[c] - start_rl[k]) for k, c in enumerate(TRAFFIC)]
            hol_err = hol - hol_ewma
            hol_ewma = 0.95 * hol_ewma + 0.05 * hol
            hol_var = 0.95 * hol_var + 0.05 * hol_err ** 2
            r = 2.8 * delivered / 1e6
            if fl.queue_reward:
                r -= rs["delay"] * (0.02 * hol / 10.0 + (2.8 * (hol - 120.0) / 90.0 if hol > 120 else 0.0)
                                    + 0.02 * math.sqrt(hol_var))
                r -= rs["loss"] * (1.5 * max(0.0, occ - 0.8) / 0.2
                                   + sum(w * 2.0 * dq[k] for k, w in enumerate((7.0, 6.0, 5.0))))
            # Preserve radio reliability terms even when removing queue-aware rewards.
            r -= rs["loss"] * (12.0 * pf + sum(w * dr[k] for k, w in enumerate((7.0, 6.0, 5.0))))
            r -= 0.10 * max(0.0, 6.0 - sinr) + 0.30 * max(0.0, -sinr)
            r -= (2.0 if sinr < cfg.sinr_rlf_db else 0.0) + (1.2 if fl.ttb and blocked and ttb < 1.3 else 0.0)
            r -= rs["energy"] * 0.030 * (cfg.e_idle_tick + cfg.e_meas*(met.meas_occasions-start_meas)
                                         + (cfg.e_daps_tick if daps_eff else 0.0)
                                         + (cfg.e_prepared_tick if daps_on else 0.0)
                                         + cfg.e_uu_msg*(met.cnt_uu-start_uu)+cfg.e_net_msg*(met.cnt_net-start_net)
                                         + cfg.e_keepalive*(met.cnt_keepalive-start_keep)+cfg.e_ho*(met.ho_attempts-start_ho)
                                         + cfg.e_rlf*(met.rlf-start_rlf)+cfg.e_rl_compute*(met.compute_decisions-start_compute))
            r -= rs["ho"] * 1.2 * (met.ho_attempts-start_ho)
            if fl.ttb and ho_raw and bd < 18.0 and abs(margin) < 1.8:
                r -= 0.8
            total_reward += r
            if agent is not None:
                if decision_available: prev = (s, selected_action, r,1)
                elif prev is not None: prev = (prev[0],prev[1],prev[2]+cfg.q_gamma**prev[3]*r,prev[3]+1)
            else:
                dd_acc += ddqn.gamma**dd_steps*r; dd_steps+=1

    if train and agent is not None and prev is not None:
        agent.update(prev[0],prev[1],prev[2])
    if train and ddqn is not None and dd_prev is not None:
        ddqn.store(dd_prev[0],dd_prev[1],dd_acc,dd_prev[0],done=True,steps=dd_steps)
    # Conservation: each arrival is delivered, dropped, lost or pending.
    for c in TRAFFIC:
        assert q.arrivals[c]==q.completed[c]+q.qdrops[c]+q.rloss[c]+len(q.q[c]), (scheme,c)
    assert met.delivered_bits==q.delivered_bits
    return met, total_reward


# ---------------------------------------------------------------- training / evaluation
def train_q(cfg, scheme, episodes, seed, show):
    agent = QAgent(cfg, eps_decay_episodes=max(10, int(episodes * 0.75)))
    rewards = []
    for e in maybe_tqdm(range(episodes), f"Train {scheme}", show):
        agent.episode = e
        c = replace(cfg, seed=seed + 1000 + e)
        _, r = run_episode(c, scheme, ExoTrace.create(c.seed, c), agent, train=True)
        rewards.append(r)
    return agent, rewards


def train_ddqn(cfg, episodes, seed, show):
    dd = DDQN(9, 3, seed + 77)
    dd.eps_decay = max(10, int(episodes * 0.75))
    rewards = []
    for e in maybe_tqdm(range(episodes), "Train DDQN_DAPS", show):
        dd.episode = e
        c = replace(cfg, seed=seed + 1000 + e)
        _, r = run_episode(c, "DDQN_DAPS", ExoTrace.create(c.seed, c), dd, train=True)
        rewards.append(r)
    return dd, rewards


def evaluate(cfg, schemes, models, runs, seed_base, show):
    res: Dict[str, List[Dict[str, float]]] = {s: [] for s in schemes}
    for r in maybe_tqdm(range(runs), "Eval runs", show):
        c = replace(cfg, seed=seed_base + r)
        trace = ExoTrace.create(c.seed, c)
        for s in schemes:
            met, _ = run_episode(c, s, trace, models.get(s) if uses_model(s) else None, train=False)
            row=run_summary(c,met)
            row["evaluation_seed"]=c.seed
            row["trajectory_sha256"]=met.trajectory_sha256
            res[s].append(row)
    return res


# ---------------------------------------------------------------- statistics
def t_crit(n):
    if sps is not None and n > 1:
        return float(sps.t.ppf(0.975, n - 1))
    return 1.96


def mean_std_ci(v):
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return (float(a.mean()) if a.size else float("nan"), float("nan"), float("nan"),
                float(np.median(a)) if a.size else float("nan"), int(a.size))
    sd = float(a.std(ddof=1))
    return float(a.mean()), sd, t_crit(a.size) * sd / math.sqrt(a.size), float(np.median(a)), int(a.size)


def summarize(res):
    out = {}
    for s, runs in res.items():
        out[s] = {}
        for k in runs[0]:
            if k not in ("trajectory_sha256", "evaluation_seed"):
                out[s][k] = mean_std_ci([r[k] for r in runs])
    return out


def boot_ci(diff, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (B, len(diff)))
    m = diff[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_test(d):
    if np.all(np.abs(d) < 1e-12):
        return 1.0, "all_zero"
    if sps is not None:
        try:
            return float(sps.wilcoxon(d).pvalue), "wilcoxon"
        except Exception:
            pass
    nz = d[np.abs(d) > 1e-12]
    k, nn = int(min((nz > 0).sum(), (nz < 0).sum())), nz.size
    return float(min(1.0, 2 * sum(math.comb(nn, j) for j in range(k + 1)) / 2 ** nn)), "exact_sign_test"


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [1.0] * len(p), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def significance(res, ref="OURS_RL_QTAB"):
    rows = []
    for b, runs in res.items():
        if b == ref:
            continue
        rb = {r["evaluation_seed"]: r for r in runs}
        ro = {r["evaluation_seed"]: r for r in res[ref]}
        if len(rb)!=len(runs) or len(ro)!=len(res[ref]) or rb.keys()!=ro.keys():
            raise ValueError("Paired evaluation requires unique, identical seed IDs")
        seeds = sorted(ro)
        if any(ro[k].get("trajectory_sha256") != rb[k].get("trajectory_sha256") for k in seeds):
            raise ValueError("Paired trajectories differ")
        pv, start = [], len(rows)
        for m in KEY_METRICS:
            xo = np.array([ro[k][m] for k in seeds]); xb = np.array([rb[k][m] for k in seeds])
            ok = np.isfinite(xo) & np.isfinite(xb); xo,xb=xo[ok],xb[ok]; n=len(xo)
            if n == 0:
                pv.append(1.0); rows.append({"baseline":b,"metric":m,"n_valid_pairs":0,"paired_p":1.0,"test":"no_valid_pairs"}); continue
            d = xo - xb
            sd = d.std(ddof=1) if n > 1 else 0.0
            lo, hi = boot_ci(d) if n > 1 else (float("nan"), float("nan"))
            hb = m.startswith(HIGHER_BETTER)
            imp = 100 * ((xo.mean() - xb.mean()) if hb else (xb.mean() - xo.mean())) / abs(xb.mean()) if abs(xb.mean())>1e-12 else float("nan")
            p, test_name = paired_test(d) if n > 1 else (1.0, "insufficient_pairs")
            pv.append(p)
            rows.append({"baseline": b, "metric": m, "ours_mean": xo.mean(), "baseline_mean": xb.mean(),
                         "n_valid_pairs":n, "diff_mean": d.mean(), "diff_boot_ci_lo": lo, "diff_boot_ci_hi": hi,
                         "cohen_dz": d.mean() / sd if sd > 1e-12 else float("nan"),
                         "improvement_pct_pos_is_better": imp if m != "utilization" else float("nan"), "paired_p": p, "test": test_name})
        for j, a in enumerate(holm(pv)):            # Holm across the 19 metrics, per baseline
            rows[start + j]["holm_p_19metrics"] = a
    return rows


def write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def flat_rows(res, extra=None):
    rows = []
    for s, runs in res.items():
        for i, r in enumerate(runs):
            d = {"scheme": s, "run": i}
            d.update(extra or {}); d.update(r); rows.append(d)
    return rows


def summary_rows(summ, extra=None):
    rows = []
    for s, ms in summ.items():
        d = {"scheme": s}
        d.update(extra or {})
        for k, (m, sd, ci, median, n) in ms.items():
            d[f"{k}_mean"], d[f"{k}_std"], d[f"{k}_ci95"] = m, sd, ci
            d[f"{k}_median"], d[f"{k}_n_valid"] = median, n
            d[f"{k}_ci95_low"], d[f"{k}_ci95_high"] = m-ci, m+ci
        rows.append(d)
    return rows


# ---------------------------------------------------------------- tuning
def objective(r: Dict[str, float]) -> float:
    avg = lambda p: float(np.mean([r[f"{p}_{c}"] for c in TRAFFIC]))
    if any(not np.isfinite(r[f"mean_delay_ms_{c}"]) for c in TRAFFIC): return float("inf")
    return avg("mean_delay_ms") + 0.25 * avg("p95_delay_ms") + 0.5 * avg("jitter_ms") + 20 * avg("loss_rate_pct") \
        + 4 * r["rlf_rate_per_min"] + 0.02 * r["energy_per_mbit"]


def tune_a3(cfg, runs, vt, seed, out, show):
    cv = replace(cfg, sim_time_s=min(vt, cfg.sim_time_s))
    rows, best, bs = [], (cfg.opt_a3_offset_db, cfg.opt_ttt_s), 1e18
    for o in maybe_tqdm([1.5, 2.0, 2.5, 3.0], "Tune A3 offset", show):
        for tt in [0.08, 0.10, 0.128, 0.16, 0.20, 0.256]:
            c = replace(cv, opt_a3_offset_db=o, opt_ttt_s=tt)
            res = evaluate(c, ["Optimized_A3_Event"], {}, runs, seed + 50_000, False)["Optimized_A3_Event"]
            sc = float(np.mean([objective(r) for r in res]))
            rows.append({"offset_db": o, "ttt_s": tt, "objective": sc})
            if sc < bs:
                bs, best = sc, (o, tt)
    write_csv(rows, os.path.join(out, "tune_a3_grid.csv"))
    return replace(cfg, opt_a3_offset_db=best[0], opt_ttt_s=best[1])


def tune_rule(cfg, samples, runs, vt, seed, out, show):
    rng = np.random.default_rng(seed + 321)
    rg = {"far_ttb": (1.0, 2.5), "measure_sinr": (4, 12), "daps_ttb": (0.6, 1.2), "daps_sinr": (2, 8),
          "daps_queue_sinr": (3, 10), "ho_ttb": (0.3, 1.0), "ho_margin": (0.0, 2.0), "ho_sinr": (-3, 1),
          "ho_ttb_weak": (0.8, 1.6), "hol_risk_ms": (60, 160), "occ_risk": (0.6, 0.9)}
    cv = replace(cfg, sim_time_s=min(vt, cfg.sim_time_s))
    cands = [RuleParams()] + [RuleParams(**{k: float(rng.uniform(*v)) for k, v in rg.items()}) for _ in range(samples)]
    rows, best, bs = [], cands[0], 1e18
    for k, rp in enumerate(maybe_tqdm(cands, "Tune rule controller", show)):
        c = replace(cv, rule_tuned=rp)
        res = evaluate(c, ["Rule_Tuned"], {}, runs, seed + 60_000, False)["Rule_Tuned"]
        sc = float(np.mean([objective(r) for r in res]))
        rows.append({"cand": k, "objective": sc, **rp.__dict__})
        if sc < bs:
            bs, best = sc, rp
    write_csv(rows, os.path.join(out, "tune_rule_search.csv"))
    return replace(cfg, rule_tuned=best)


# ---------------------------------------------------------------- plotting
def lab(s):
    return s.replace("_", "\n", 1) if len(s) > 14 else s


def plot_errors(vals):
    return vals if np.any(np.isfinite(vals)) else None


def bar_class(summ, schemes, metric, title, yl, path):
    x, w = np.arange(len(schemes)), 0.26
    plt.figure(figsize=(max(9, 1.2 * len(schemes)), 5))
    for k, c in enumerate(TRAFFIC):
        plt.bar(x + (k - 1) * w, [summ[s][f"{metric}_{c}"][0] for s in schemes], w,
                yerr=plot_errors([summ[s][f"{metric}_{c}"][2] for s in schemes]), capsize=2, label=c)
    plt.xticks(x, [s for s in schemes], rotation=30, ha="right", fontsize=8)
    plt.ylabel(yl); plt.title(title + " (mean, 95% CI)"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=180); plt.close()


def bar_scalar(summ, schemes, metric, title, yl, path):
    plt.figure(figsize=(max(8, 1.0 * len(schemes)), 4.5))
    plt.bar(range(len(schemes)), [summ[s][metric][0] for s in schemes], yerr=plot_errors([summ[s][metric][2] for s in schemes]), capsize=3)
    plt.xticks(range(len(schemes)), schemes, rotation=30, ha="right", fontsize=8)
    plt.ylabel(yl); plt.title(title + " (mean, 95% CI)"); plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()


def plot_main(out, summ, schemes):
    for m, t, y in [("mean_delay_ms", "Mean delay", "ms"), ("p95_delay_ms", "P95 delay", "ms"),
                    ("jitter_ms", "Jitter", "ms"), ("loss_rate_pct", "Loss", "%")]:
        bar_class(summ, schemes, m, t, y, os.path.join(out, f"{m}_by_class_ci.png"))
    for m, t, y in [("handover_rate_per_min", "HO rate", "/min"), ("rlf_rate_per_min", "RLF rate", "/min"),
                    ("signalling_msgs_per_s", "Signalling", "msg/s"), ("energy_per_mbit", "Energy per Mbit", "EU/Mbit"),
                    ("avg_throughput_mbps", "Throughput", "Mbps"), ("pingpong_rate_pct", "Ping-pong", "%")]:
        bar_scalar(summ, schemes, m, t, y, os.path.join(out, f"{m}_ci.png"))
    comps = ["idle", "measurement", "signalling", "keepalive", "daps", "handover", "rlf_reestablishment", "rl_compute"]
    plt.figure(figsize=(max(8, len(schemes)), 5)); bot = np.zeros(len(schemes))
    for c in comps:
        v = np.array([summ[s][f"en_{c}_per_mbit"][0] for s in schemes]); plt.bar(range(len(schemes)), v, bottom=bot, label=c); bot += v
    plt.xticks(range(len(schemes)), schemes, rotation=30, ha="right", fontsize=8); plt.ylabel("EU / Mbit")
    plt.legend(fontsize=7); plt.title("Energy breakdown"); plt.tight_layout()
    plt.savefig(os.path.join(out, "energy_breakdown.png"), dpi=180); plt.close()


def plot_sweep(rows, param, schemes, out, xlabel):
    mets = [("mean_delay_ms_video", "Mean delay video (ms)"), ("p95_delay_ms_data", "P95 delay data (ms)"),
            ("jitter_ms_data", "Jitter data (ms)"), ("loss_rate_pct_video", "Loss video (%)"),
            ("handover_rate_per_min", "HO rate (/min)"), ("rlf_rate_per_min", "RLF rate (/min)"),
            ("signalling_msgs_per_s", "Signalling (msg/s)"), ("energy_per_mbit", "Energy (EU/Mbit)"),
            ("avg_throughput_mbps", "Goodput (Mbps)"), ("p95_delay_ms_video","P95 delay video (ms)"),
            ("loss_rate_pct_data","Loss data (%)"), ("pingpong_rate_pct","Ping-pong (%)")]
    fig, ax = plt.subplots(3, 4, figsize=(20, 11))
    for a, (m, yl) in zip(ax.ravel(), mets):
        for s in schemes:
            rr = sorted([r for r in rows if r["scheme"] == s], key=lambda r: r["value"])
            xs = [r["value"] for r in rr]; ys = np.array([r[f"{m}_mean"] for r in rr]); ci = np.array([r[f"{m}_ci95"] for r in rr])
            a.plot(xs, ys, marker="o", ms=3, lw=2.2 if s == "OURS_RL_QTAB" else 1.0, label=s)
            a.fill_between(xs, ys - ci, ys + ci, alpha=0.12)
        a.set_xlabel(xlabel); a.set_ylabel(yl); a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"sweep_{param}.png"), dpi=150); plt.close()


def run_sweep(cfg, models, schemes, speeds, loads, runs, seed, out, show):
    rows, raw = [], []
    for param, vals in (("speed_mps", speeds), ("load_scale", loads)):
        prow = []
        for v in maybe_tqdm(vals, f"Sweep {param}", show):
            c = replace(cfg, **{param: v})
            res = evaluate(c, schemes, models, runs, seed + 80_000, False)
            raw += flat_rows(res, {"parameter":param,"value":v})
            summ = summarize(res)
            prow += summary_rows(summ, {"parameter": param, "value": v})
        rows += prow
        plot_sweep(prow, param, schemes, out, param)
    write_csv(rows, os.path.join(out, "sweep_speed_load.csv"))
    write_csv(raw, os.path.join(out, "sweep_speed_load_raw.csv"))


def run_energy_sens(res, cfg, schemes, out, factors=(0.5, 2.0)):
    rows, raw = [], []
    for p in ("meas", "daps", "keepalive", "msg_energy", "message_count"):
        for f in (1.0,) + tuple(factors):
            for scheme in schemes:
                vals, sigs = [], []
                for row in res[scheme]:
                    cnt = {k[4:]: row[k] for k in row if k.startswith("cnt_")}
                    scale = {"msg" if p == "msg_energy" else p: f}
                    if p == "message_count":
                        # Scale procedure message counts, not keepalive events.
                        cnt["uu"] *= f; cnt["net"] *= f
                    comps = energy_components(cnt, cfg, scale)
                    mb=row["cnt_delivered_mbit"]
                    e=sum(comps.values())/mb if mb>0 else float("nan")
                    sig=(cnt["uu"]+cnt["net"]+cnt["keepalive"])/(cnt["ticks"]*cfg.tick_s)
                    vals.append(e); sigs.append(sig)
                    raw.append(dict(scaled_constant=p,factor=f,scheme=scheme,evaluation_seed=row["evaluation_seed"],energy_per_mbit=e,signalling_msgs_per_s=sig))
                rows += summary_rows(summarize({scheme:[dict(energy_per_mbit=e,signalling_msgs_per_s=m) for e,m in zip(vals,sigs)]}),dict(scaled_constant=p,factor=f))
    write_csv(rows, os.path.join(out,"energy_sensitivity.csv"))
    write_csv(raw, os.path.join(out,"energy_sensitivity_raw.csv"))


def run_pingpong_stress(cfg, models, schemes, runs, seed, out, show):
    c = replace(cfg, turn_scale=4.0, boundary_turn_boost=25.0, meas_sigma=4.0, shadow_sigma=6.0)
    res = evaluate(c, schemes, models, runs, seed + 95_000, show)
    summ = summarize(res)
    write_csv(flat_rows(res), os.path.join(out,"pingpong_stress_raw.csv"))
    write_csv(summary_rows(summ), os.path.join(out, "pingpong_stress_summary.csv"))
    plt.figure(figsize=(max(9, len(schemes)), 4.5))
    for k,(m,w) in enumerate([( "pingpong_rate_pct",3.5)]+[(f"pingpong_rate_pct_w{w}s",w) for w in (10,15,20)]):
        plt.bar(np.arange(len(schemes))+(k-1.5)*.19,[summ[s][m][0] for s in schemes],.19,
                yerr=plot_errors([summ[s][m][2] for s in schemes]),capsize=2,label=f"{w} s")
    plt.xticks(range(len(schemes)),schemes,rotation=30,ha="right",fontsize=8)
    plt.ylabel("Ping-pong rate (%)"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out,"pingpong_stress.png"),dpi=180); plt.close()


def save_model(model,path):
    if isinstance(model,DDQN):
        np.savez_compressed(path,**model.p)
    else:
        keys=sorted(model.Q)
        np.savez_compressed(path,states=np.asarray(keys,dtype=np.int16).reshape(-1,9),
                            q_values=np.asarray([model.Q[k] for k in keys],dtype=np.float32).reshape(-1,4))


def reviewer_sweeps(cfg, models, a, show):
    # Frozen-policy tests: no tuning or selection using these held-out scenario results.
    schemes=["Baseline_A3_Event","Optimized_A3_Event","Always_DAPS_A3","Rule_Tuned","OURS_RL_QTAB"]
    threshold = {
        "mask_far_ttb_s":[.8,1.2,1.6,2.0,2.4], "mask_daps_ttb_s":[.6,.9,1.2,1.5,1.8],
        "safety_ttb_s":[1.,1.5,2.,2.5,3.], "safety_sinr_db":[4.,6.,8.],
        "safety_queue_sinr_db":[6.,8.,10.], "safety_occ":[.5,.6,.72,.8,.9],
        "mask_occ":[.6,.7,.8,.9], "mask_hol_ms":[60.,120.,180.],
        "daps_timer_action_s":[.25,.4,.55,.75,1.], "daps_timer_safety_s":[.5,.75,.95,1.25,1.5],
        "daps_cooldown_action_s":[.2,.45,.9], "daps_cooldown_safety_s":[.1,.25,.5],
        "lockout_s":[0.,3.,6.,9.,12.,15.], "confirm_ticks":[1,3,5,7,10]}
    radio={"daps_ho_int_s":[.01,.03,.05],"ho_int_s":[.04,.06,.10],"meas_gap_prob":[0.,.03,.07,.15],
           "gap_capacity_factor":[.35,.55,.8],"outage_capacity_factor":[.05,.15,.3],
           "floor_idle":[.0005,.0015,.003],"per_amplitude":[.04,.085,.15],"per_slope":[1.1,2.2,4.4],
           "ho_fail_prob":[.005,.01,.03],"interference_activity":[.3,.6,.9],
           "daps_source_service_fraction":[0.,.5,1.]}
    scenarios={"burst_mult":[1.5,3.2,5.],"burst_on":[.01,.02,.04],"burst_off":[.025,.05,.1],
               "blockage_prob_per_s":[.005,.014,.04],"blockage_atten_db":[5.,18.,30.],
               "isd_m":[250.,500.,750.],"turn_scale":[.5,1.,3.],"shadow_sigma":[2.,4.2,8.],
               "meas_sigma":[.8,1.9,4.]}
    groups=[]
    for active,name,grid in ((a.threshold_sens,"threshold_sensitivity",threshold),(a.radio_sens,"radio_sensitivity",radio),(a.scenario_sweep,"scenario_sensitivity",scenarios)):
        if active:
            cases=[]
            for param,values in grid.items():
                if a.quick: values=[values[0],values[-1]]
                for v in values: cases.append((param,str(v),{param:v}))
            groups.append((name,cases))
    if a.scenario_sweep:
        groups.append(("combined_scenarios",[("scenario","nominal",{}),("scenario","slow_light",{"speed_mps":3.,"load_scale":.75}),
                       ("scenario","fast_heavy_blocked",{"speed_mps":30.,"load_scale":2.2,"blockage_prob_per_s":.04,"burst_mult":5.}),
                       ("scenario","dense_turning",{"isd_m":250.,"turn_scale":3.})]))
    if a.joint_sens or a.pareto:
        cases=[("joint","nominal",{})]
        rng=np.random.default_rng(a.seed+7654321)
        for k in range(3 if a.quick else 24):
            params={p:float(rng.choice(threshold[p])) for p in ("mask_far_ttb_s","mask_daps_ttb_s","safety_ttb_s","safety_occ","daps_timer_action_s","daps_cooldown_action_s","lockout_s")}
            cases.append(("joint",str(k),params))
        groups.append(("joint_sensitivity",cases))
    for name,cases in groups:
        raw,rows=[],[]
        selected=schemes if name in ("scenario_sensitivity","combined_scenarios","radio_sensitivity") else ["Rule_Tuned","OURS_RL_QTAB"]
        for param,value,changes in maybe_tqdm(cases,name,show):
            c=replace(cfg,**changes)
            rr=evaluate(c,selected,models,a.sweep_runs,a.seed+180000,False)
            meta={"parameter":param,"value":value,"overrides_json":json.dumps(changes,sort_keys=True)}
            raw+=flat_rows(rr,meta); rows+=summary_rows(summarize(rr),meta)
        write_csv(raw,os.path.join(a.out,name+"_raw.csv"))
        write_csv(rows,os.path.join(a.out,name+"_summary.csv"))
        if name=="joint_sensitivity" and a.pareto:
            # Four minimization objectives; no ranking by a cherry-picked scalar.
            objectives=("p95_delay_ms_video_mean","loss_rate_pct_video_mean","signalling_msgs_per_s_mean","energy_per_mbit_mean")
            feasible=[x for x in rows if all(np.isfinite(x[m]) for m in objectives) and x["zero_goodput_mean"]==0]
            front=[]
            for x in feasible:
                x["pareto_nondominated"]=not any(all(y[m]<=x[m] for m in objectives) and any(y[m]<x[m] for m in objectives) for y in feasible)
                if x["pareto_nondominated"]: front.append(x)
            write_csv(feasible,os.path.join(a.out,"pareto_all.csv")); write_csv(front,os.path.join(a.out,"pareto_front.csv"))
            plt.figure(figsize=(7,5))
            for scheme in selected:
                q=[x for x in feasible if x["scheme"]==scheme]
                plt.scatter([x["energy_per_mbit_mean"] for x in q],[x["p95_delay_ms_video_mean"] for x in q],label=scheme,alpha=.6)
            plt.xlabel("Energy (EU/Mbit)"); plt.ylabel("Video P95 delay (ms)"); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(a.out,"pareto_projection.png"),dpi=180); plt.close()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_2d")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sim_time_s", type=float, default=600.0)
    ap.add_argument("--train_episodes", type=int, default=220)
    ap.add_argument("--ddqn_episodes", type=int, default=-1, help="default = train_episodes")
    ap.add_argument("--eval_runs", type=int, default=10)
    ap.add_argument("--speed_mps", type=float, default=12.0)
    ap.add_argument("--ttt_s",type=float,default=0.16,help="nominal V2 value; use .20 for manuscript A3 TTT")
    ap.add_argument("--daps_source_service_fraction",type=float,default=0.0,help="optional source-service fraction during DAPS overlap; nominal V2=0")
    ap.add_argument("--load_scale", type=float, default=1.45)
    ap.add_argument("--no_timebar", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test configuration")
    ap.add_argument("--tune_a3", action="store_true")
    ap.add_argument("--tune_rule", action="store_true", help="tune the no-RL rule controller (R1)")
    ap.add_argument("--tune_rule_samples", type=int, default=40)
    ap.add_argument("--val_runs", type=int, default=3)
    ap.add_argument("--val_time_s", type=float, default=150.0)
    ap.add_argument("--run_ablation", action="store_true")
    ap.add_argument("--ablation_train_episodes", type=int, default=-1)
    ap.add_argument("--sweep", action="store_true", help="speed & load curves (R6)")
    ap.add_argument("--sweep_runs", type=int, default=10)
    ap.add_argument("--sweep_speeds", type=float, nargs="+", default=[3, 6, 12, 20, 30])
    ap.add_argument("--sweep_loads", type=float, nargs="+", default=[1.0, 1.45, 1.8, 2.2])
    ap.add_argument("--energy_sens", action="store_true")
    ap.add_argument("--pingpong_stress", action="store_true")
    ap.add_argument("--convergence_seeds", type=int, default=0, help="extra independently trained agents for learning-curve bands")
    ap.add_argument("--reward_sens", action="store_true")
    ap.add_argument("--reward_sens_episodes", type=int, default=-1, help="default: same budget as main training")
    ap.add_argument("--reward_sens_runs", type=int, default=-1, help="default: same count as main evaluation")
    ap.add_argument("--scenario_sweep", action="store_true")
    ap.add_argument("--threshold_sens", action="store_true")
    ap.add_argument("--radio_sens", action="store_true")
    ap.add_argument("--joint_sens", action="store_true")
    ap.add_argument("--pareto", action="store_true")
    ap.add_argument("--all_reviews", action="store_true", help="enable all reviewer experiments")
    a = ap.parse_args()
    if a.all_reviews:
        a.tune_a3=a.tune_rule=a.run_ablation=a.sweep=a.energy_sens=a.pingpong_stress=True
        a.reward_sens=a.scenario_sweep=a.threshold_sens=a.radio_sens=a.joint_sens=a.pareto=True
        a.convergence_seeds=max(2,a.convergence_seeds)
    if a.sim_time_s<.01 or a.train_episodes<=0 or a.eval_runs<=0 or a.speed_mps<0 or a.load_scale<0 or a.sweep_runs<=0 or a.val_runs<=0 or a.val_time_s<.01: ap.error("positive simulation/training/evaluation counts and nonnegative speed/load required")
    if not 0<=a.daps_source_service_fraction<=1 or a.ttt_s<=0: ap.error("DAPS source fraction must be in [0,1] and TTT positive")
    if a.reward_sens_episodes<=0: a.reward_sens_episodes=a.train_episodes
    if a.reward_sens_runs<=0: a.reward_sens_runs=a.eval_runs
    if a.quick:
        a.sim_time_s, a.train_episodes, a.eval_runs, a.ablation_train_episodes = 5.0, 2, 2, 2
        a.sweep_runs, a.val_time_s, a.val_runs, a.tune_rule_samples = 1, 5.0, 1, 2
        a.sweep_speeds, a.sweep_loads, a.reward_sens_episodes, a.reward_sens_runs = [6, 20], [1.0, 2.0], 2, 1
        if a.convergence_seeds: a.convergence_seeds = 1
    show = not a.no_timebar
    os.makedirs(a.out, exist_ok=True)
    cfg = Cfg(sim_time_s=a.sim_time_s, seed=a.seed, speed_mps=a.speed_mps, load_scale=a.load_scale,
              ttt_s=a.ttt_s,daps_source_service_fraction=a.daps_source_service_fraction)
    notes = ["Serving cell is explicit state; nearest-cell initialization and measured cell search after RLF.",
             "Common full-grid same-frequency scan per measurement occasion; filtered noisy RSRP, 1 dB switching hysteresis; talk-less gates scans. Normalized scan cost not per cell.",
             "Rule_Tuned has the same inputs, mask, safety, confirmation and lockout as OURS_RL_QTAB but no learning. Defaults are used unless --tune_rule is enabled.",
             "OURS_RL_QTAB = same tuned-rule prior as Rule_Tuned + greedy Q override when Q-advantage > rl_override_margin.",
             "RL ablations are retrained for their own configuration.",
             "Energy unit EU is normalized and uncalibrated; use energy_sensitivity.csv.",
             "Always_DAPS_A3 means DAPS-assisted for every HO, not continuous dual connectivity. DAPS reservation is not dual-active; 30/60 ms interruptions are shared model assumptions. No PHY/RRC conformance claim.",
             "Radio: common cell-indexed log-distance reference with all-cell effective interference; not TR 38.901 or calibrated real-world radio.",
             "Local sensing/proposal plus network execution; charged UL MobilityRequest proxy for every preparation and HO; risk/change reports rate-limited. Queue/position assumed locally available; not calibrated additional telemetry or protocol conformance.",
             "Traffic is single UE, homogeneous grid and abstract traffic classes; not a multi-RAT or multi-UE validation.",
             "KD-IoV / multi-UE coordination is NOT evaluated here (design-level extension only).",
             "DDQN_DAPS is an adapted learning baseline, not a reproduction of reference 21.",
             "Sensitivity and scenario sweeps use frozen policies; reward and architecture ablations are retrained.",
             "Override execution counters are observational associations, not causal counterfactuals.",
             "Mean delay standard deviation is the jitter proxy; utilization is a busy-tick fraction.",
             "The nine-feature Q state is partially observable; no optimality guarantee.",
             "95% marginal mean CI: Student t with SciPy; normal approximation otherwise. Paired bootstrap over seeds; Holm per baseline across 19 metrics.",
             "NaN denotes undefined values; valid sample counts and no-delivery flags are exported.",
             "Abl_No_TTB_Gating retains TTB in the observation/reward but removes boundary-conditioned rules and gates; Abl_No_TTB additionally removes TTB features and boundary reward.",
             "Abl_No_QueueReward removes HOL, occupancy and queue-drop penalties while retaining radio losses. Abl_No_QueueRisk removes queue observation and triggers only.",
             "Abl_RL_Only retains basic physical feasibility (fresh positive margin and dwell), not the proposed mask, prior, safety, confirmation or lockout."]

    with open(os.path.join(a.out,"config.json"),"w") as f: json.dump(asdict(cfg),f,indent=2)
    if a.tune_a3:
        cfg = tune_a3(cfg, a.val_runs, a.val_time_s, a.seed, a.out, show)
    if a.tune_rule:
        cfg = tune_rule(cfg, a.tune_rule_samples, a.val_runs, a.val_time_s, a.seed, a.out, show)
    with open(os.path.join(a.out,"config.json"),"w") as f: json.dump(asdict(cfg),f,indent=2)
    with open(os.path.join(a.out, "tuned_params.json"), "w") as f:
        json.dump({"opt_a3_offset_db": cfg.opt_a3_offset_db, "opt_ttt_s": cfg.opt_ttt_s,
                   "rule_default": cfg.rule_default.__dict__, "rule_tuned": cfg.rule_tuned.__dict__}, f, indent=2)

    agent, rewards = train_q(cfg, "OURS_RL_QTAB", a.train_episodes, a.seed, show)
    ddqn, dd_rewards = train_ddqn(cfg, a.ddqn_episodes if a.ddqn_episodes > 0 else a.train_episodes, a.seed, show)
    models = {"OURS_RL_QTAB": agent, "DDQN_DAPS": ddqn}
    save_model(agent, os.path.join(a.out,"qtable.npz"))
    save_model(ddqn, os.path.join(a.out,"ddqn.npz"))
    with open(os.path.join(a.out,"run_arguments.json"),"w") as f: json.dump(vars(a),f,indent=2)
    with open(os.path.join(a.out,"environment.json"),"w") as f:
        json.dump({"python":platform.python_version(),"numpy":np.__version__,"matplotlib":matplotlib.__version__,
                   "source_sha256":hashlib.sha256(open(__file__,"rb").read()).hexdigest(),
                   "ci_method":"student_t" if sps is not None else "normal_approximation"},f,indent=2)

    res = evaluate(cfg, MAIN, models, a.eval_runs, a.seed + 20_000, show)
    summ = summarize(res)
    write_csv(flat_rows(res), os.path.join(a.out, "per_run_metrics.csv"))
    write_csv(summary_rows(summ), os.path.join(a.out, "summary_mean_std_ci.csv"))
    write_csv(significance(res), os.path.join(a.out, "paired_significance_vs_ours.csv"))
    write_csv([{"scheme": s, **{k: summ[s][k][0] for k in summ[s] if k.startswith("msg_") or k in ("signalling_msgs_per_s", "uu_msgs_per_s")}} for s in MAIN],
              os.path.join(a.out, "signalling_by_message_type.csv"))
    write_csv([{"message": k, "total_msgs": v[0], "uu_msgs": v[1]} for k, v in MSG_TABLE.items()], os.path.join(a.out, "message_table.csv"))
    plot_main(a.out, summ, MAIN)

    qs = agent.stats()
    with open(os.path.join(a.out, "qtable_stats.json"), "w") as f:
        json.dump(qs, f, indent=2)
    plt.figure(figsize=(9, 4.5))
    plt.plot(rewards, label="OURS_RL_QTAB"); plt.plot(dd_rewards, label="DDQN_DAPS")
    plt.xlabel("episode"); plt.ylabel("episode reward"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "training_reward.png"), dpi=180); plt.close()
    write_csv([{"episode": i, "ours": r, "ddqn": (dd_rewards[i] if i < len(dd_rewards) else "")} for i, r in enumerate(rewards)],
              os.path.join(a.out, "training_rewards.csv"))

    if a.convergence_seeds > 0:
        curves = [rewards]
        multi_raw = flat_rows({"OURS_RL_QTAB":res["OURS_RL_QTAB"]}, {"training_seed":a.seed})
        for k in range(a.convergence_seeds):
            ag, rw = train_q(cfg, "OURS_RL_QTAB", a.train_episodes, a.seed + 1_000_000 * (k + 1), show)
            curves.append(rw)
            rr = evaluate(cfg, ["OURS_RL_QTAB"], {"OURS_RL_QTAB":ag}, a.eval_runs, a.seed+20_000, False)
            multi_raw += flat_rows(rr, {"training_seed":a.seed+1_000_000*(k+1)})
            save_model(ag, os.path.join(a.out,f"qtable_seed_{k+1}.npz"))
        write_csv(multi_raw, os.path.join(a.out,"multiseed_evaluation_raw.csv"))
        arr = np.array(curves); mu, sd = arr.mean(0), arr.std(0,ddof=1)
        plt.figure(figsize=(9, 4.5)); plt.plot(mu); plt.fill_between(range(len(mu)), mu - sd, mu + sd, alpha=0.25)
        plt.title(f"Learning curve over {len(curves)} training seeds (mean Â± sd)"); plt.xlabel("episode"); plt.ylabel("reward")
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "learning_curve_multiseed.png"), dpi=180); plt.close()
        write_csv([{"episode": i, "mean": mu[i], "std": sd[i]} for i in range(len(mu))], os.path.join(a.out, "learning_curve_multiseed.csv"))

    if a.energy_sens:
        run_energy_sens(res, cfg, MAIN, a.out)

    abl_models = {}
    if a.run_ablation:
        abl_models = {"OURS_RL_QTAB": agent}
        for s in ABL:
            if is_q_learner(s):
                abl_models[s], _ = train_q(cfg, s, (a.ablation_train_episodes if a.ablation_train_episodes>0 else a.train_episodes), a.seed, show)
                save_model(abl_models[s],os.path.join(a.out,s+".npz"))
        ab_schemes = PROPOSED + ["Rule_Tuned"] + ABL
        ab_res = evaluate(cfg, ab_schemes, abl_models, a.eval_runs, a.seed + 30_000, show)
        ab_sum = summarize(ab_res)
        write_csv(flat_rows(ab_res), os.path.join(a.out, "ablation_per_run_metrics.csv"))
        write_csv(summary_rows(ab_sum), os.path.join(a.out, "ablation_summary_mean_std_ci.csv"))
        write_csv(significance(ab_res), os.path.join(a.out, "ablation_paired_significance_vs_ours.csv"))
        for m, t, y in [("mean_delay_ms", "Ablation mean delay", "ms"), ("jitter_ms", "Ablation jitter", "ms"), ("loss_rate_pct", "Ablation loss", "%")]:
            bar_class(ab_sum, ab_schemes, m, t, y, os.path.join(a.out, f"ablation_{m}.png"))
        bar_scalar(ab_sum, ab_schemes, "energy_per_mbit", "Ablation energy", "EU/Mbit", os.path.join(a.out, "ablation_energy.png"))
        bar_scalar(ab_sum, ab_schemes, "signalling_msgs_per_s", "Ablation signalling", "msg/s", os.path.join(a.out, "ablation_signalling.png"))

    if a.sweep:
        run_sweep(cfg, models, MAIN, a.sweep_speeds, a.sweep_loads, a.sweep_runs, a.seed, a.out, show)
    if a.pingpong_stress:
        stress_models = {**models, **abl_models}
        if "Abl_No_HO_Lockout" not in stress_models:
            stress_models["Abl_No_HO_Lockout"],_ = train_q(cfg,"Abl_No_HO_Lockout",a.train_episodes,a.seed,show)
        run_pingpong_stress(cfg, stress_models, MAIN+["Abl_No_HO_Lockout"], a.sweep_runs, a.seed, a.out, show)

    if a.reward_sens:
        rows, raw = [], []
        for grp in ["delay", "loss", "energy", "ho"]:
            for f in [0.5, 1.0, 2.0]:
                c = replace(cfg, reward_scale={**cfg.reward_scale, grp: f})
                ag, _ = train_q(c, "OURS_RL_QTAB", a.reward_sens_episodes, a.seed + 7, False)
                rr = evaluate(cfg, ["OURS_RL_QTAB"], {"OURS_RL_QTAB": ag}, a.reward_sens_runs, a.seed + 40_000, False)
                meta={"reward_group":grp,"factor":f}
                rows += summary_rows(summarize(rr),meta)
                raw += flat_rows(rr,meta)
        write_csv(rows, os.path.join(a.out, "reward_sensitivity.csv"))
        write_csv(raw, os.path.join(a.out,"reward_sensitivity_raw.csv"))

    reviewer_sweeps(cfg, models, a, show)

    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"notes": notes, "main_schemes": MAIN, "external_baselines": EXTERNAL, "same_input_rule": SAME_INPUT,
                   "proposed": PROPOSED, "ablations": ABL, "qtable": qs, "n_eval_runs": a.eval_runs,
                   "means": {s: {k: (summ[s][k][0] if np.isfinite(summ[s][k][0]) else None) for k in KEY_METRICS} for s in MAIN}}, f, indent=2, allow_nan=False)
    print("Saved to", a.out)
    print("Q-table:", qs)
    for s in MAIN:
        print(f"{s:24s} delay_v={summ[s]['mean_delay_ms_video'][0]:.2f} jit_d={summ[s]['jitter_ms_data'][0]:.2f} "
              f"loss_v={summ[s]['loss_rate_pct_video'][0]:.3f} HO/min={summ[s]['handover_rate_per_min'][0]:.2f} "
              f"RLF/min={summ[s]['rlf_rate_per_min'][0]:.2f} sig={summ[s]['signalling_msgs_per_s'][0]:.1f} "
              f"E/Mbit={summ[s]['energy_per_mbit'][0]:.1f}")


if __name__ == "__main__":
    main()
