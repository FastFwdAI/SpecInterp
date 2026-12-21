"""Exact enumeration of every random choice a piece of code makes (depth-first replay).

EnumRNG has the TorchRNG interface (bernoulli, categorical, children).  enumerate_outcomes(fn) runs fn(rng) once per
leaf of the choice tree: the first len(forced) choices are forced, every later choice takes its first branch, and the
trace of branch counts tells the driver where to backtrack.  Zero-probability branches are never taken, so the sum
of the returned probabilities is 1 up to rounding.  Correct whenever the sequence of choice points is a deterministic
function of the earlier choices (true for tree.run_round with a deterministic model).
"""
from __future__ import annotations

from collections import defaultdict

import torch


class EnumRNG:
    def __init__(self, forced):
        self.forced = forced
        self.i = 0
        self.nbranch = []
        self.chosen = []
        self.prob = 1.0

    def _choose(self, probs, values):
        c = self.forced[self.i] if self.i < len(self.forced) else 0
        self.nbranch.append(len(values))
        self.chosen.append(c)
        self.prob *= probs[c]
        self.i += 1
        return values[c]

    def bernoulli(self, a):
        a = float(a)
        ps, vs = [], []
        if a > 0:
            ps.append(min(a, 1.0)); vs.append(True)
        if a < 1:
            ps.append(1.0 - max(a, 0.0)); vs.append(False)
        return self._choose(ps, vs)

    def categorical(self, w):
        w = w.detach().to(torch.float64).cpu()
        tot = float(w.sum())
        idx = [int(i) for i in (w > 0).nonzero().flatten().tolist()]
        return self._choose([float(w[i]) / tot for i in idx], idx)

    def children(self, Q, K):
        out = [[self.categorical(Q[r]) for _ in range(K)] for r in range(Q.shape[0])]
        return torch.tensor(out, dtype=torch.long, device=Q.device)


def enumerate_outcomes(fn, max_leaves=10 ** 8):
    """{outcome: probability} over all leaves of fn's choice tree; outcome = fn(rng) (hashable)."""
    res = defaultdict(float)
    forced = []
    n = 0
    while True:
        rng = EnumRNG(forced)
        out = fn(rng)
        res[out] += rng.prob
        n += 1
        if n > max_leaves:
            raise RuntimeError("too many leaves")
        nb, ch = rng.nbranch, rng.chosen
        i = len(nb) - 1
        while i >= 0 and ch[i] + 1 >= nb[i]:
            i -= 1
        if i < 0:
            break
        forced = ch[:i] + [ch[i] + 1]
    return dict(res), n
