"""Static-tree speculative sampling with two AR models (drafter D, target T), model-agnostic.

Wrapper contract (wrappers.py): an object with attributes V (vocabulary), N (number of tokens of a full sample),
device, and a method

    dists(seqs, cond, from_pos=0) -> float64 [B, n + 1 - from_pos, V]

seqs: LongTensor [B, n] of tokens (all rows the same length n, the committed prefix plus a tree path); row b, output
index i is the model's processed next-token law (official CFG / temperature / filtering, softmax in float64) after
seqs[b, :from_pos + i].  Wrappers run a cache-free causal forward per row, so every node gets its exact conditional.

One round from the committed prefix h (length n), branching factors (K_1, ..., K_d):
  d_eff = min(d, N - n - 1)  (so that at most N tokens are committed); if d_eff = 0 the round samples one token
  from the target law at h (flag 't').
  Level l = 1..d_eff: ONE drafter pass over all current partial paths (prefix + path) gives q at every node of level
  l-1; each such node draws K_l children i.i.d. from its q (duplicates allowed, each child its own node).
  ONE target pass over all root-to-leaf paths gives p at every node (p at depth l of a path = output index l).
  Verification top-down: at the current node run the verifier on its children (verifiers.decide, never looking
  below the node); accepted child -> descend (flag 'a'); all rejected -> commit the fallback token (flag 'f') and
  end; accepted leaf -> commit a bonus token from the target's p after the leaf (flag 'b') and end.
  Node v at level l has index i; its children are i*K_{l+1} + c at level l+1; its p is read from the first leaf
  below it (path index i * prod_{m>l} K_m).

Verifiers: 'specinfer' (SpecInfer recursive rejection sampling), ('tilt-mcsd', s) (SpecInterp), the baselines of
baselines.py ('lenient', 'cactus', 'mix', 'cascade'), and 'wrong-deepest' (a deliberately WRONG variant used only as a
negative control in tests: at every node it runs every child's RRS test, then follows the passing child whose own
subtree gives the deepest accepted path, i.e. it looks at descendants).  It is biased only through a node with K >= 2
that HAS descendants.  Node logs: l, K, beta, kl, acc.

Randomness: TorchRNG(seed) draws every uniform from ONE CPU torch.Generator (float64), and categorical draws are
inverse-CDF on float64 cumsums (zero-mass entries are never drawn), so the stream does not depend on the device.
Host syncs per round on CUDA: the children of all levels reach the host in one transfer (at the first verified node),
the categorical draws pass u as a python float (no pageable upload), the children draws upload u from pinned memory.

Round modes: round_mode='sequential' (the default; environment SPECTREE_ROUND_MODE overrides the default) is the
per-node loop above (plan_fn -> verifiers.decide).  round_mode='batched' runs the same drafting and target pass
(_draft, shared by both modes: same model calls, same rng.children draws), then verifies the round with
round_gpu.verify_round: every node that may be visited is planned per level with verifiers.plan_nodes, the acceptance
table of all children and (TorchRNG) the fallback / bonus token of every candidate node are computed on the device,
ONE transfer, then the walk on the host with the same uniforms in the same order (same tokens, flags, acc_children and
node logs as the sequential path).  round_opts (dict) is passed to round_gpu.verify_round.  plan_fn is not used in
batched mode (ValueError if given); 'wrong-deepest' always runs sequentially.

Timing (opt-in): Counter.seconds is host time around model.dists, which on CUDA measures the asynchronous launch, not
the forward.  With SPECTREE_TIME_SYNC=1 every model call is bracketed by torch.cuda.synchronize, and run_round adds
info['timing'] = dict(children_s, verify_s, sync=True).  Default off: nothing changes (no extra key, no sync).
"""
from __future__ import annotations

import math
import os
import time

import torch

import verifiers as VF

F64 = torch.float64
ROUND_MODE = os.environ.get("SPECTREE_ROUND_MODE", "sequential")      # 'sequential' (default) | 'batched'
TIME_SYNC = os.environ.get("SPECTREE_TIME_SYNC", "0") == "1"           # timing runs: sync around model calls (CUDA)


class TorchRNG:
    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(int(seed))

    def bernoulli(self, a):
        return float(torch.rand((), dtype=F64, generator=self.g)) < a

    def categorical(self, w):
        # u enters as a python float (c[-1:] * u is the same float64 product as u * c[-1]): no pageable host-to-device
        # copy of u, which would synchronise on CUDA
        c = torch.cumsum(w.to(F64), 0)
        u = float(torch.rand((), dtype=F64, generator=self.g))
        return int(torch.searchsorted(c, c[-1:] * u, right=True).clamp(max=c.numel() - 1))

    def children(self, Q, K):
        c = torch.cumsum(Q.to(F64), -1)
        u = torch.rand(Q.shape[0], K, dtype=F64, generator=self.g)
        u = u.pin_memory().to(c.device, non_blocking=True) if c.is_cuda else u.to(c.device)   # (same values)
        idx = torch.searchsorted(c.contiguous(), (u * c[:, -1:]).contiguous(), right=True)
        return idx.clamp(max=Q.shape[-1] - 1)


def _prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out


class Counter:
    def __init__(self):
        self.passes = 0
        self.rows = 0
        self.tokens = 0
        self.seconds = 0.0


def _now(dev, sync):
    if sync and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def _call(model, seqs, cond, from_pos, ctr):
    t0 = _now(seqs.device, TIME_SYNC)
    out = model.dists(seqs, cond, from_pos=from_pos)
    if TIME_SYNC and seqs.device.type == "cuda":
        torch.cuda.synchronize(seqs.device)
    ctr.passes += 1
    ctr.rows += int(seqs.shape[0])
    ctr.tokens += int(seqs.shape[0]) * int(seqs.shape[1])
    ctr.seconds += time.perf_counter() - t0
    return out


def _draft(drafter, target, cond, h, Ks, rng, dc, tc, tm=None):
    """drafting (one drafter pass and one rng.children draw per level) and the ONE target pass of a round with
    d = len(Ks) >= 1 levels.  Returns (P [n_leaves, d + 1, V], qs (list of [n_l, V]), level_paths (list of
    [n_l, l] token paths), stride (leaves below one node of level l)).  Shared by both round modes.  tm (dict, timing
    runs only): adds the synchronised time of the children draws to tm['children_s']."""
    n = int(h.numel())
    d = len(Ks)
    paths = h.new_zeros((1, 0))
    level_paths, qs = [paths], []
    for l, K in enumerate(Ks):
        seqs = torch.cat([h[None].expand(paths.shape[0], n), paths], 1)
        q = _call(drafter, seqs, cond, n + l, dc)[:, 0]                  # [n_l, V] q at the level-l nodes
        if tm is not None:
            tc0 = _now(q.device, True)
        ch = rng.children(q, K).to(paths.device)                         # [n_l, K]
        if tm is not None:
            tm["children_s"] += _now(q.device, True) - tc0
        qs.append(q)
        paths = torch.cat([paths.repeat_interleave(K, 0), ch.reshape(-1, 1)], 1)
        level_paths.append(paths)
    seqs = torch.cat([h[None].expand(paths.shape[0], n), paths], 1)
    P = _call(target, seqs, cond, n, tc)                                 # [n_leaves, d + 1, V]
    stride = [_prod(Ks[l:]) for l in range(d + 1)]                       # leaves below one node of level l
    return P, qs, level_paths, stride


def _terminal_target(kind, knob, p, q):
    """Apply the ensemble / Cascades-Diff target to bonus and tail tokens."""
    p = p.to(F64) / p.to(F64).sum(-1, keepdim=True)
    q = q.to(F64) / q.to(F64).sum(-1, keepdim=True)
    if kind == "mix":
        return (1.0 - knob) * p + knob * q
    defer = q.max(-1, keepdim=True).values < p.max(-1, keepdim=True).values - knob
    return torch.where(defer, p, q)


def run_round(drafter, target, cond, h, branching, verifier, rng, N, plan_fn=None, node_logs=True, round_mode=None,
              round_opts=None):
    """One round from the committed prefix h (LongTensor [n]).  Returns (tokens list, flags list, info dict).
    round_mode: None (= ROUND_MODE, i.e. $SPECTREE_ROUND_MODE or 'sequential') | 'sequential' | 'batched' (see the
    module docstring); round_opts: keyword arguments of round_gpu.verify_round (batched mode only)."""
    kind, s = VF.parse_verifier(verifier)
    mode = round_mode or ROUND_MODE
    if mode not in ("sequential", "batched"):
        raise ValueError(f"round_mode must be 'sequential' or 'batched', got {mode!r}")
    batched = mode == "batched" and kind != "wrong-deepest"
    if batched and plan_fn is not None:
        raise ValueError("round_mode='batched' plans with verifiers.plan_nodes; plan_fn is not supported")
    plan_fn = plan_fn or VF.plan_node
    n = int(h.numel())
    d = min(len(branching), N - n - 1)
    Ks = list(branching[:d])
    dc, tc = Counter(), Counter()
    info = dict(n0=n, d_eff=d, Ks=Ks, acc_children=[], nodes=[])
    if d <= 0:
        p = _call(target, h[None], cond, n, tc)[0, 0]
        if kind in ("mix", "cascade"):
            q = _call(drafter, h[None], cond, n, dc)[0, 0]
            p = _terminal_target(kind, s, p, q)
        tok = rng.categorical(p)
        info.update(acc_depth=0, drafter=vars(dc), target=vars(tc))
        return [tok], ["t"], info
    tm = dict(children_s=0.0, sync=True) if TIME_SYNC else None
    P, qs, level_paths, stride = _draft(drafter, target, cond, h, Ks, rng, dc, tc, tm)
    if kind in ("mix", "cascade"):
        # Include the extra draft forward in wall-clock and pass counters.
        # Both sequential and batched verification receive the corrected bonus.
        leaves = level_paths[-1]
        seqs = torch.cat([h[None].expand(leaves.shape[0], n), leaves], 1)
        q_bonus = _call(drafter, seqs, cond, n + d, dc)[:, 0]
        P = P.clone()
        P[:, d] = _terminal_target(kind, s, P[:, d], q_bonus)
    if tm is not None:
        tv0 = _now(P.device, True)
    if batched:
        import round_gpu  # noqa: PLC0415  (lazy: the sequential path never imports it)
        toks, flags = round_gpu.verify_round(kind, s, Ks, P, qs, level_paths, stride, rng, node_logs, info,
                                             **(round_opts or {}))
        info.update(acc_depth=len(info["acc_children"]), drafter=vars(dc), target=vars(tc))
        if tm is not None:
            tm["verify_s"] = _now(P.device, True) - tv0
            info["timing"] = tm
        return toks, flags, info

    def p_at(l, i):
        return P[i * stride[l], l]

    ch_host = []                         # the children of EVERY level, fetched to the host once per round at the first

    def children_of(l, i):               # use (after the first plan is queued), instead of one .tolist() sync per node
        if not ch_host:
            ch_host.append(torch.cat([level_paths[m + 1][:, m] for m in range(d)]).tolist())
            ch_host.append([0] + [sum(level_paths[m + 1].shape[0] for m in range(j + 1)) for j in range(d)])
        K = Ks[l]
        o = ch_host[1][l] + i * K
        return [int(t) for t in ch_host[0][o:o + K]]

    toks, flags = [], []
    if kind == "wrong-deepest":
        def explore(l, i):
            """(depth, accepted tokens, terminal) of the deepest accepted path below node (l, i): it runs the tests
            of every child and of every passing child's subtree (looks at descendants).  terminal = ('f', residual)
            or ('b', leaf index); the final token is drawn only for the chosen path."""
            ch = children_of(l, i)
            passed, R = VF.rrs_all_tests(p_at(l, i) / p_at(l, i).sum(), qs[l][i] / qs[l][i].sum(), ch, rng)
            best = None
            for c, ok in enumerate(passed):
                if not ok:
                    continue
                j = i * Ks[l] + c
                if l + 1 == d:
                    cand = (1, [ch[c]], ("b", j))
                else:
                    sd, st, term = explore(l + 1, j)
                    cand = (1 + sd, [ch[c]] + st, term)
                if best is None or cand[0] > best[0]:
                    best = cand
            if best is None:
                return 0, [], ("f", R)
            return best
        depth, toks, term = explore(0, 0)
        flags = ["a"] * depth
        if term[0] == "b":
            toks = toks + [rng.categorical(p_at(d, term[1]))]
        else:
            toks = toks + [rng.categorical(term[1])]
        flags.append(term[0])
        info.update(acc_depth=depth)
    else:
        node = 0
        for l in range(d):
            K = Ks[l]
            plan = plan_fn(kind, s, p_at(l, node), qs[l][node], K)
            ch = children_of(l, node)
            k, tok = VF.decide(plan, ch, rng)
            if node_logs:
                nl = dict(l=l, K=K, beta=plan.beta, kl=plan.kl, acc=k)
                info["nodes"].append(nl)
            toks.append(tok)
            if k < 0:
                flags.append("f")
                break
            flags.append("a")
            info["acc_children"].append(k)
            node = node * K + k
        else:
            toks.append(rng.categorical(p_at(d, node)))
            flags.append("b")
        info.update(acc_depth=len(info["acc_children"]))
    info.update(drafter=vars(dc), target=vars(tc))
    if tm is not None:
        tm["verify_s"] = _now(P.device, True) - tv0
        info["timing"] = tm
    return toks, flags, info


def generate(drafter, target, cond, branching, verifier, rng, n_tokens=None, prefix=None, plan_fn=None,
             node_logs=True, progress=None, round_mode=None, round_opts=None):
    """Generate until N tokens are committed.  Returns (tokens LongTensor [N], rounds list of info dicts; each info
    also carries 'tokens' and 'flags' of the round).  round_mode / round_opts: see run_round."""
    N = int(n_tokens if n_tokens is not None else target.N)
    assert drafter.V == target.V, (drafter.V, target.V)
    dev = target.device
    h = torch.zeros(0, dtype=torch.long, device=dev) if prefix is None else torch.as_tensor(prefix, device=dev).long()
    rounds = []
    while h.numel() < N:
        toks, flags, info = run_round(drafter, target, cond, h, branching, verifier, rng, N, plan_fn, node_logs,
                                      round_mode, round_opts)
        info["tokens"], info["flags"] = toks, flags
        rounds.append(info)
        h = torch.cat([h, torch.tensor(toks, dtype=torch.long, device=dev)])
        if progress is not None:
            progress(h, rounds)
    assert h.numel() == N
    return h, rounds


def summarize(rounds):
    """per-sample numbers: rounds, tokens per round, accepted drafts, passes, sum of per-node KL(M||p)."""
    nr = len(rounds)
    ntok = sum(len(r["tokens"]) for r in rounds)
    acc = sum(r["acc_depth"] for r in rounds)
    kl = sum(nd["kl"] for r in rounds for nd in r["nodes"])
    return dict(rounds=nr, tokens=ntok, tokens_per_round=ntok / max(nr, 1), accepted=acc,
                drafter_passes=sum(r["drafter"]["passes"] for r in rounds),
                target_passes=sum(r["target"]["passes"] for r in rounds),
                drafter_rows=sum(r["drafter"]["rows"] for r in rounds),
                target_rows=sum(r["target"]["rows"] for r in rounds),
                drafter_s=sum(r["drafter"]["seconds"] for r in rounds),
                target_s=sum(r["target"]["seconds"] for r in rounds),
                kl_sum=kl)
