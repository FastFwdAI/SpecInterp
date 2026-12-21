"""Tiny synthetic two-model AR (lookup tables) and the INDEPENDENT expected laws (numpy).

TableModel follows the wrapper contract of tree.py.  random_pair(V, L, seed) makes target / drafter tables over all
prefixes of length < L with deliberate edge cases per prefix: q zero where p > 0, p zero where q > 0, one-hot q,
one-hot p, p = q, ratio ties.

expected_joint(...) is the law of (tokens, flags) implied by the theory, computed without the engine:
a hidden Markov chain on (prefix, round start n0, depth l).  At depth l < d_eff = min(d, L - n0 - 1) the node with
K = K_{l+1} children emits y as an accepted draft ('a', go to depth l+1) with mass acc(y) and as a fallback ('f', new
round) with mass fb(y), acc + fb = M (node law); at depth d_eff > 0 a bonus token ~ p ('b'); if d_eff = 0 one token
~ p ('t').  Node splits (numpy float64), RRS on the node target M:
  specinfer  M = p,  fb = W_K R_K (residual chain R_0 = M, R_{j+1} = norm((R_j - q)_+), W_K = prod_j |(R_j - q)_+|),
             acc = M - fb
  tilt-mcsd  M = the engine's SpecInterp node law (verifiers.plan_node; an input here, checked against an
             independent clip-law solver in test_verifiers.py), then the same RRS split.  s = 0: M = p.
"""
from __future__ import annotations

import itertools
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


class TableModel:
    def __init__(self, table, V, N, device="cpu"):
        self.V, self.N, self.device = V, N, torch.device(device)
        self.T = {k: torch.tensor(v, dtype=torch.float64, device=self.device) for k, v in table.items()}

    def dists(self, seqs, cond=None, from_pos=0):
        B, n = seqs.shape
        rows = seqs.tolist()
        out = torch.empty(B, n + 1 - from_pos, self.V, dtype=torch.float64, device=self.device)
        for b in range(B):
            for i in range(from_pos, n + 1):
                out[b, i - from_pos] = self.T[tuple(rows[b][:i])]
        return out


def _edge(rng, p, q, kind):
    V = len(p)
    if kind == 1:                       # q = 0 somewhere p > 0
        q[rng.integers(V)] = 0.0
    elif kind == 2:                     # p = 0 somewhere q > 0
        p[rng.integers(V)] = 0.0
    elif kind == 3:                     # one-hot q
        q[:] = 0.0; q[rng.integers(V)] = 1.0
    elif kind == 4:                     # p = q
        q[:] = p
    elif kind == 5:                     # ratio ties: q proportional to p on two tokens
        i, j = rng.choice(V, 2, replace=False)
        q[j] = q[i] * p[j] / p[i]
    elif kind == 6:                     # one-hot p
        p[:] = 0.0; p[rng.integers(V)] = 1.0
    if p.sum() == 0:
        p[0] = 1.0
    if q.sum() == 0:
        q[0] = 1.0
    return p / p.sum(), q / q.sum()


def random_pair(V, L, seed, alpha=0.8):
    rng = np.random.default_rng(seed)
    PT, PD = {}, {}
    for n in range(L):
        for h in itertools.product(range(V), repeat=n):
            p = rng.dirichlet(np.full(V, alpha)); q = rng.dirichlet(np.full(V, alpha))
            kind = int(rng.integers(0, 10))                    # 0 and 7..9 generic
            p, q = _edge(rng, p, q, kind if kind <= 6 else 0)
            PT[h], PD[h] = p, q
    return PT, PD


def ar_law(PT, V, L):
    out = {}
    for seq in itertools.product(range(V), repeat=L):
        pr = 1.0
        for i in range(L):
            pr *= PT[seq[:i]][seq[i]]
        out[seq] = pr
    return out


# ---------------------------------------------------------------------------------------------- independent splits
def clip_law_np(p, q, s, iters=200):
    """b = 1 TILT law clip(q, A p, A e^s p) (q restricted to supp p), A by bisection on ln A in [-s, 0]."""
    q = np.where(p > 0, q, 0.0)
    c = math.exp(s)
    lo, hi = -s, 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi); A = math.exp(mid)
        g = np.minimum(np.maximum(q, A * p), c * A * p).sum()
        if g <= p.sum():
            lo = mid
        else:
            hi = mid
    A = math.exp(0.5 * (lo + hi))
    M = np.minimum(np.maximum(q, A * p), c * A * p)
    return M / M.sum()


def rrs_chain_np(M, q, K):
    """(R_K, W_K) of SpecInfer's residual chain on target M (numpy, written independently of the engine)."""
    R, W = np.array(M, dtype=np.float64), 1.0
    for _ in range(K):
        Rn = np.clip(R - q, 0.0, None)
        t = float(Rn.sum())
        W *= t
        if t > 0:
            R = Rn / t
    return R, W


def engine_tilt_law(p, q, K, s):
    """the engine's SpecInterp node law M (verifiers.plan_node('tilt-mcsd', ...)), as numpy."""
    import verifiers as VF
    pt = torch.tensor(p, dtype=torch.float64)
    qt = torch.tensor(q, dtype=torch.float64)
    return VF.plan_node("tilt-mcsd", s, pt, qt, K).M.numpy()


def node_split(kind, s, p, q, K):
    if kind == "specinfer" or (kind == "tilt-mcsd" and s == 0):
        M = p
    elif kind == "tilt-mcsd":
        M = engine_tilt_law(p, q, K, s)
    else:
        raise ValueError(kind)
    R, W = rrs_chain_np(M, q, K)
    fb = W * R
    return M - fb, fb


def expected_joint(PT, PD, V, L, branching, kind, s=0.0):
    """{(tokens, flags): prob} of the full length-L sample, from the hidden Markov chain above."""
    d = len(branching)
    cache = {}

    def split(h, K):
        key = (h, K)
        if key not in cache:
            cache[key] = node_split(kind, s, PT[h], PD[h], K)
        return cache[key]

    states = {((), (), 0, 0): 1.0}
    out = defaultdict(float)
    while states:
        new = defaultdict(float)
        for (toks, flags, n0, l), pr in states.items():
            n = len(toks)
            if n == L:
                out[(toks, flags)] += pr
                continue
            de = min(d, L - n0 - 1)
            if l == de:
                f = "t" if de == 0 else "b"
                for y in range(V):
                    if PT[toks][y] > 0:
                        new[(toks + (y,), flags + (f,), n + 1, 0)] += pr * PT[toks][y]
                continue
            acc, fb = split(toks, branching[l])
            for y in range(V):
                if acc[y] > 0:
                    new[(toks + (y,), flags + ("a",), n0, l + 1)] += pr * acc[y]
                if fb[y] > 0:
                    new[(toks + (y,), flags + ("f",), n + 1, 0)] += pr * fb[y]
        states = new
    return dict(out)


def marginal(joint):
    out = defaultdict(float)
    for (toks, _), pr in joint.items():
        out[toks] += pr
    return dict(out)


def compare(a, b):
    keys = set(a) | set(b)
    diffs = [abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys]
    return dict(max_abs=max(diffs), tv=0.5 * sum(diffs), n_keys=len(keys))
