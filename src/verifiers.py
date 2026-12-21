"""Node-level verifiers for a static token tree, torch float64 (CPU or GPU).

One node v has target law p (the target model's processed next-token law at v), draft law q (the drafter's law at v)
and K children c_1..c_K drawn i.i.d. from q.  A verifier inspects the children in order, accepts at most one, and if
it rejects all K emits a fallback token.  It never looks below v.

  specinfer     SpecInfer recursive rejection sampling (RRS): R_1 = p; accept c_k w.p. min(1, R_k(c_k)/q(c_k)), else
                R_{k+1} = norm((R_k - q)_+); fallback ~ R_{K+1}.  Output law p (lossless).
  tilt-mcsd     SpecInterp (method string 'tilt-mcsd:<s>', alias 'specinterp:<s>'): the clipped law M_s at every
                candidate-bearing node (the K-aware law at two-candidate parents, see tilt_mcsd.py), followed by the
                same multi-candidate RRS as specinfer with initial residual M_s.  s = 0 is SpecInfer.
                'tilt-mcsd-ref' selects the sorted reference law instead of the GPU fast law.  Plans retain the
                original p, the emitted M and the true KL(M||p).
  baselines     'lenient:<l>', 'cactus:<delta>', 'mix:<alpha>' (static DIVERSED), 'cascade:<theta>' (Speculative
                Cascades, Diff rule); see baselines.py.
  wrong-deepest a deliberately biased variant used only as a negative control in tests (see tree.py).

Every random decision goes through an rng object with three methods (tree.TorchRNG for runs, tests/enum_rng.EnumRNG
for exact enumeration): bernoulli(a) -> bool, categorical(w) -> int (w a 1-D nonnegative tensor), children(Q, K) ->
LongTensor [n, K] of i.i.d. draws from the rows of Q.

Devices: plan_node with CUDA p, q routes to verifiers_gpu.plan_node (float64 on the device, fixed shapes, CUDA graphs
per (kind, V, K, s); scalar fields materialised in one transfer at decide()), and decide() routes the resulting
GPUNodePlan to verifiers_gpu.decide (same rng consumption, same acceptance formulas on the host).  Environment
SPECTREE_GPU_VERIFIERS=torch runs this module's generic torch code on the device instead.  CPU inputs never reach the
GPU code.  plan_nodes(kind, s, P, Q, K) plans B nodes at once.  diag: plan_node / plan_nodes take diag=True (default)
and pass it to verifiers_gpu on CUDA inputs only (diag=False: only what sampling needs; same decisions); the CPU path
never reads it.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os

import torch

F64 = torch.float64
HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------------ b = 1 TILT law
def _load_tilt_law():
    cands = [os.environ.get("SPECTREE_TILT_DIR"), os.path.join(HERE, "lib", "tilt_interp")]
    for d in cands:
        if d and os.path.isfile(os.path.join(d, "tilt_law.py")):
            path = os.path.join(d, "tilt_law.py")
            spec = importlib.util.spec_from_file_location("tilt_law", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.SOURCE = os.path.abspath(path)
            mod.MD5 = hashlib.md5(open(path, "rb").read()).hexdigest()
            return mod
    raise ImportError(f"tilt_law.py not found in {cands}")


TL = _load_tilt_law()
kappa = TL.kappa

import baselines as BL  # noqa: E402  (lossy baselines mix / cascade / lenient / cactus)


def rrs_chain_beta(p, q, K):
    """acceptance of RRS: 1 - prod_j TV(R_j, q)."""
    R, W = p, 1.0
    for _ in range(K):
        Rn = torch.clamp(R - q, min=0.0)
        t = float(Rn.sum())
        W *= t
        if t > 0:
            R = Rn / t
    return 1.0 - W


# ------------------------------------------------------------------------------------------------ node plans
class NodePlan:
    """everything the decision at one node needs: kind, K, emitted law M (= p for exact verifiers), q, beta
    (acceptance probability of the node law), kl = KL(M||p), s, s_eff = min(s, 700), method, tilt_error (fields not
    computed are None)."""
    __slots__ = ("kind", "K", "p", "q", "M", "beta", "kl", "s", "method", "s_eff", "tilt_error")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


def _check_s(s):
    s = float(s)
    if not (s >= 0 and math.isfinite(s)):           # rejects nan, negatives and inf
        raise ValueError(f"tilt-mcsd needs a finite s >= 0, got {s} (the s = inf hard-cut endpoint is not implemented)")
    return s


def parse_verifier(v):
    """'specinfer' | 'tilt-mcsd:<s>' | 'specinterp:<s>' (alias of tilt-mcsd) | 'tilt-mcsd-ref:<s>' | 'wrong-deepest' |
    (kind, s) -> (kind, s); s finite, >= 0.  Baselines (baselines.py): 'mix:<alpha>', 'cascade:<theta>',
    'lenient:<l>', 'cactus:<delta>' -> (kind, knob)."""
    bl = BL.parse(v)
    if bl is not None:
        return bl
    if isinstance(v, (tuple, list)):
        if len(v) != 2:
            raise ValueError(f"verifier tuple must be (kind, s), got {v!r}")
        kind, s = v[0], float(v[1])
    elif isinstance(v, str) and v.startswith("specinterp"):       # user-facing alias of 'tilt-mcsd:<s>'
        head, sep, tail = v.partition(":")
        if head != "specinterp" or sep != ":" or ":" in tail:
            raise ValueError(f"expected 'specinterp:<s>', got {v!r}")
        kind, s = "tilt-mcsd", float(tail)
    elif isinstance(v, str) and v.startswith("tilt-mcsd"):
        head, sep, tail = v.partition(":")
        if head not in ("tilt-mcsd", "tilt-mcsd-ref") or sep != ":" or ":" in tail:
            raise ValueError(f"expected 'tilt-mcsd:<s>' or 'tilt-mcsd-ref:<s>', got {v!r}")
        kind, s = head, float(tail)
    else:
        kind, s = v, 0.0
    if kind not in ("specinfer", "tilt-mcsd", "tilt-mcsd-ref", "wrong-deepest"):
        raise ValueError(f"unknown verifier {v!r}")
    if kind in ("tilt-mcsd", "tilt-mcsd-ref"):
        s = _check_s(s)
    return kind, s


_GPU_IMPL = os.environ.get("SPECTREE_GPU_VERIFIERS", "fast")      # 'fast' (verifiers_gpu) | 'torch'


def _gpu():
    import verifiers_gpu  # noqa: PLC0415  (lazy: CPU-only runs never import it)
    return verifiers_gpu


def plan_nodes(kind, s, P, Q, K, need_beta=True, diag=True):
    """B nodes at once (rows of P, Q [B, V]): CUDA -> verifiers_gpu.plan_nodes (one batched device computation),
    otherwise a list of plan_node calls.  diag: passed to verifiers_gpu only (CUDA); ignored on the CPU."""
    if kind in BL.KINDS:                                     # baselines: per-node torch path on any device
        return [BL.plan_node(kind, s, P[b], Q[b], K, need_beta) for b in range(P.shape[0])]
    if P.is_cuda and _GPU_IMPL != "torch":
        return _gpu().plan_nodes(kind, s, P, Q, K, need_beta=need_beta, diag=diag)
    return [plan_node(kind, s, P[b], Q[b], K, need_beta) for b in range(P.shape[0])]


def plan_node(kind, s, p, q, K, need_beta=True, diag=True):
    """p, q: [V] float64 laws on one device (renormalised here); K >= 1 children.  CUDA inputs: see the module
    docstring (Devices); diag is passed to verifiers_gpu only (CUDA), the CPU path never reads it."""
    if kind in BL.KINDS:
        return BL.plan_node(kind, s, p, q, K, need_beta)
    if p.is_cuda and _GPU_IMPL != "torch":
        return _gpu().plan_node(kind, s, p, q, K, need_beta=need_beta, diag=diag)
    p = p / p.sum()
    q = q / q.sum()
    if kind in ("specinfer", "wrong-deepest"):
        beta = rrs_chain_beta(p, q, K) if need_beta else None
        return NodePlan(kind=kind, K=K, p=p, q=q, M=p, beta=beta, kl=0.0, s=0.0)
    if kind in ("tilt-mcsd", "tilt-mcsd-ref"):
        s = _check_s(s)
        import tilt_mcsd as _TM                      # K = 2 nodes: K-aware clip law (kaware_law.py, SPECTREE_KAWARE)
        if s != 0 and _TM.FUSED:                             # the fused grid law (tilt_fused_ref on the CPU)
            M = _TM.target(p, q, s, K=K)[0].to(F64)
        elif s != 0 and K == 2 and _TM.KAWARE:
            M = _TM.target(p, q, s, reference=True, K=2)[0].to(F64)
        else:
            M = p if s == 0 else TL.tilt_law(p, q, s)[0].to(F64)
        import tilt_law_gpu as TLG
        return NodePlan(kind=kind, K=K, p=p, q=q, M=M, s=s, s_eff=min(s, 700.0),
                        beta=rrs_chain_beta(M, q, K) if need_beta else None,
                        kl=0.0 if s == 0 else float(TLG.kl_rows(M, p)),
                        method="tilt-reference+mcsd", tilt_error=0.0)
    raise ValueError(kind)


def decide(plan, children, rng):
    """run the sequential test on the children (python ints, in draw order).  Returns (k, token): k = index of the
    accepted child or -1 (then token is the fallback draw)."""
    if plan.kind in BL.KINDS:
        return BL.decide(plan, children, rng)
    if getattr(plan, "on_gpu", False):
        return _gpu().decide(plan, children, rng)
    q = plan.q
    if plan.kind in ("specinfer", "wrong-deepest", "tilt-mcsd", "tilt-mcsd-ref"):
        R = plan.M
        for j, y in enumerate(children):
            qy = float(q[y])
            if qy <= 0:
                raise RuntimeError(f"child {y} has q = 0")
            if rng.bernoulli(min(1.0, float(R[y]) / qy)):
                return j, y
            Rn = torch.clamp(R - q, min=0.0)
            t = float(Rn.sum())
            if t > 0:
                R = Rn / t
        return -1, rng.categorical(R)
    raise ValueError(plan.kind)


def rrs_all_tests(p, q, children, rng):
    """(wrong variant) run every child's RRS test with the residual chain advanced as if all earlier children were
    rejected; returns (list of passed flags, final residual R_{K+1})."""
    R, passed = p, []
    for y in children:
        passed.append(bool(rng.bernoulli(min(1.0, float(R[y]) / float(q[y])))))
        Rn = torch.clamp(R - q, min=0.0)
        t = float(Rn.sum())
        if t > 0:
            R = Rn / t
    return passed, R


def node_output_law(plan):
    """exact emitted law and acceptance of a plan (no sampling): for tests / logs."""
    if plan.kind in BL.KINDS:
        return plan.M, plan.beta
    if plan.kind in ("specinfer", "wrong-deepest", "tilt-mcsd", "tilt-mcsd-ref"):
        return plan.M, rrs_chain_beta(plan.M, plan.q, plan.K)
    return plan.M, plan.beta
