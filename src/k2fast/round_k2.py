"""Grouped plans of SpecInterp levels inside round_gpu's batched round ('fast-mcsd' level descriptors).

round_gpu.verify_round uses this module for every 'tilt-mcsd' level with s > 0 on CUDA: the candidate nodes of one or
more consecutive levels are planned in ONE verifiers_gpu.plan_nodes call (plan_group), and every candidate carries a
self-check status value st >= 0 (st > 0 <=> flagged): st = 0 if the fused law's error flag tilt_error <= 1e-12, else
that error.  The st vector of every fast level rides in the segment's ONE existing device-to-host transfer (n doubles
per level, after the node-log scalars).  The walk: a VISITED flagged node is re-planned with the reference path
(round_gpu's plan_node with 'tilt-mcsd-ref') and decided by the sequential decide() on that plan with the SAME uniforms
(ReplayRNG serves the predrawn ones from the node's entry index; without predraw the round's rng itself), so the
decisions before it are unaffected and the node's decision is the sequential path's.  Counted in info['fast'] per
round and in round_gpu.STATS ('fast_planned', 'fast_flagged', 'fast_visited', 'fast_fallbacks').
Fingerprints: every fast row carries verifiers_gpu.fp_rows(M) when verifiers_gpu.USE_FP (CUDA).
The baselines of baselines.py never get a fast descriptor, and round_gpu never groups or merges a segment that has a
baseline level (round_gpu._has_bl).
"""
from __future__ import annotations

import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.append(HERE)            # appended (lowest priority): no module name clashes with the code root,
if ROOT not in sys.path:             # tests/ or kv/
    sys.path.append(ROOT)

F64 = torch.float64
INF = math.inf
TINY = 5e-324

FORCE = None                         # tests only: 'all' (every fast candidate flagged) | 'odd' (odd rows) | None


def switches():
    """everything that changes what a fast level computes beyond verifiers_gpu.switches() (round_gpu's graph key of a
    segment with fast levels): the test hook."""
    return (FORCE,)


def is_fast(lv):
    return isinstance(lv, tuple) and len(lv) == 4 and lv[0] == "fast-mcsd"


def level_desc(kind, s, K, node_logs, cfg):
    """the fast descriptor (hashable; part of the graph key) of a level, or None (round_gpu's own planning):
      ('fast-mcsd', s, 'independent-tilt', K)   tilt-mcsd, s > 0, on CUDA (round_gpu sets cfg = dict(tilt=True))."""
    if cfg is None or not s > 0:
        return None
    if cfg.get("tilt") and kind == "tilt-mcsd":
        return ("fast-mcsd", float(s), "independent-tilt", K)
    return None


# ================================================================================================ plans
def use_fp(dev, record=False):
    """fingerprint columns in the fast rows: verifiers_gpu.USE_FP on CUDA (as every other plan row; the CPU reference
    plans have no rows), and ALWAYS when recording (fp_record=True, any device; a recording run is eager and never
    timed)."""
    if record:
        return True
    if dev.type == "cuda":
        import verifiers_gpu as VG  # noqa: PLC0415
        return bool(VG.USE_FP)
    return False


def _status_k1(err, tol):
    return torch.where(err <= tol, torch.zeros_like(err), torch.nan_to_num(err, nan=INF).clamp(min=TINY))


def _force(st):
    if FORCE is None:
        return st
    if FORCE == "all":
        return torch.ones_like(st)
    if FORCE == "odd":
        ar = torch.arange(st.shape[0], device=st.device)
        return torch.where(ar % 2 == 1, torch.ones_like(st), st)
    raise ValueError(f"round_k2.FORCE must be None, 'all' or 'odd', got {FORCE!r}")


def plan_group(desc, kind, P, Q, K, node_logs, fp):
    """plans of B candidate nodes of one or more consecutive levels with the same fast descriptor (rows P, Q [B, V]):
    (list of B GPUNodePlan, st [B] float64 on the device, the flat block).  Fixed shapes, no host synchronisation."""
    tag, s, impl, opt = desc
    if tag == "fast-mcsd":
        import verifiers_gpu as VG
        plans = VG.plan_nodes("tilt-mcsd", s, P, Q, K, diag=node_logs)
        for pl in plans:
            pl.fast = desc
        flat = plans[0].__dict__["_blk"]
        assert flat is not None and flat.ndim == 2
        col = plans[0].__dict__["_off"]["tilt_error"][0]
        st = _force(_status_k1(flat[:, col], 1e-12))
        return plans, st, flat
    raise ValueError(desc)


def set_blocks(plans, flat, b0, b1):
    """the plans of one level (rows b0..b1 of the group's flat block) get that [n, L] view as _blk."""
    blk = flat[b0:b1]
    for pl in plans:
        pl.__dict__["_blk"] = blk


# ================================================================================================ fallback walk
class ReplayRNG:
    """the TorchRNG interface on the predrawn uniforms U from index t (round_gpu's walk): bernoulli(a) = U[t] < a
    (TorchRNG.bernoulli), categorical(w) = TorchRNG.categorical with u = U[t] (float64 cumsum, searchsorted(c,
    c[-1] u, right=True), clamped); t advances by one per call, exactly as the sequential path consumes its generator."""

    def __init__(self, U, t):
        self.U, self.t = U, int(t)

    def _u(self):
        u = self.U[self.t]
        self.t += 1
        return u

    def bernoulli(self, a):
        return self._u() < a

    def categorical(self, w):
        u = self._u()
        c = torch.cumsum(w.to(F64), 0)
        return int(torch.searchsorted(c, c[-1:] * u, right=True).clamp(max=c.numel() - 1))


def new_round_info():
    return dict(planned=0, flagged=0, visited=0, visited_flagged=0, fallbacks=0, status_max=0.0, levels=[])


def count(info_fast, n_planned, stv):
    """per-segment counters from the transferred status values (host floats); returns the number flagged."""
    nf = sum(1 for v in stv if v > 0)
    info_fast["planned"] += n_planned
    info_fast["flagged"] += nf
    if nf:
        info_fast["status_max"] = max(info_fast["status_max"], max(stv))
    return nf


def summarize_rounds(rounds):
    """sum of info['fast'] over rounds (timing runs: flags and fallbacks per run), None if no round had fast levels."""
    tot = None
    for r in rounds:
        f = r.get("fast")
        if f is None:
            continue
        if tot is None:
            tot = dict(planned=0, flagged=0, visited=0, visited_flagged=0, fallbacks=0, status_max=0.0)
        for k in ("planned", "flagged", "visited", "visited_flagged", "fallbacks"):
            tot[k] += f[k]
        tot["status_max"] = max(tot["status_max"], f["status_max"])
    return tot


def make_record(kind, s, K, p_raw, q_raw, children, plan, status, fixed):
    """a record of a visited fast node (fp_record=True): raw inputs (CPU float64 copies), children, the law M, the
    device fingerprint of the fast law, its status and whether the walk replaced it by the reference plan."""
    if kind == "tilt-mcsd":
        return dict(kind=kind, s=float(s), K=int(K), p=p_raw.detach().cpu().to(F64).clone(),
                    q=q_raw.detach().cpu().to(F64).clone(), children=list(children),
                    M=plan.M.detach().cpu().clone(), fp=plan.fingerprint(),
                    fast=dict(desc=list(plan.fast), status=float(status), fixed=bool(fixed)))
    raise ValueError(kind)
