"""KV-cache static-tree engine: run_round_kv / generate_kv with the semantics of tree.run_round /
tree.generate BY CONSTRUCTION, and run_ar_kv (the target alone, one token per step, same adapter).

How.  run_round_kv calls tree.run_round itself (unchanged file, imported) with two proxy models (KVRole) in place of
the cache-free wrappers.  tree.run_round / tree._draft call model.dists(seqs, cond, from_pos) with the same seqs as
always (committed prefix h + tree paths) in the same order, interleaved with the same rng.children draws; the proxy
answers each call from its KV cache instead of a cache-free forward.  So drafting order, children (rng.children(q, K)
on [n_l, V] in node order i * K + c), node plans (verifiers.plan_node per node, or round_gpu.verify_round with
round_mode='batched'), decide / fallback / bonus and every rng draw are the code of tree.py / verifiers / round_gpu,
in their order; only the laws come from the KV forward.  After tree.run_round returns, both caches are committed from
info['acc_children'].  ('wrong-deepest' does not fill acc_children: refused.)

Round from the committed prefix h (n tokens), effective branching Ks = branching[:d], d = min(len, N - n - 1):
  layout  tree node (level m >= 1, index i) sits at cache slot n + 1 + off[m] + i in BOTH caches (off[m] = number of
          nodes of levels 1..m-1) and at RoPE position n + m (siblings share it).  Slot n is the last committed token
          h[n-1] (or the class token if n = 0).
  drafter level 0: the drafter's pending tokens (positions c_D .. n: the tokens its cache has not seen yet, 1 or 2;
          at n = 0 the class token) as one causal chunk -> q at the root; then c_D = n + 1.
          level l = 1..d-1: ONE chunk with all n_l level-l nodes (seqs[:, n + l - 1]); each sees slots 0..n, its
          ancestors and itself -> q at the level-l nodes.  (Leaves are never fed to the drafter.)
  target  ONE chunk: its pending token (position n; at n = 0 the class token) + all tree nodes of levels 1..d (level
          order); the pending token sees the committed prefix and itself, each node slots 0..n + ancestors + itself.
          The outputs (root law + one law per node) are gathered into tree.run_round's layout
          P[leaf, l] = law at the level-l ancestor of the leaf  ([n_leaves, d + 1, V]).
          d = 0 (n = N - 1): only the pending token -> the law after h.
  commit  accepted path (m, i_m), m = 1..a (a = len(acc_children)): K/V of slots n + 1 + off[m] + i_m -> n + m;
          target c_T = n + 1 + a; drafter a_D = min(a, d - 1) (its leaves were never fed), c_D = n + 1 + a_D.  A chain
          (1,1,1,1) has i_m = 0, off[m] = m - 1: nothing to move.  The emitted fallback / bonus token (and, after an
          all-accepted round, the drafter's leaf token) is pending and processed at the start of the next round.
  chain   every chunk of (1,1,1,1) is causal -> the adapter's chain fast path (no explicit mask; flash in bf16).
The end of the image is handled as in tree.run_round (d shrinks so that at most N tokens are committed; the deepest
position fed is N - 1).

Exactness note: tree.generate and generate_kv consume the rng identically; their tokens coincide whenever the two
forwards give the same decisions (fp32: they differ only by rounding, so a decision can flip only if a uniform falls
within that rounding of a threshold; kv/test_kv_engine.py part b checks this, NOT run yet).  In bf16 the laws are
those of the bf16 model evaluated in the engine's chunks (a node's law depends on the chunk only through rounding).

Phases (phases=True, timing runs only): tree.TIME_SYNC is switched on for the call (syncs around every model call:
info['drafter']['seconds'] / info['target']['seconds'] become forward times incl. the proxy's slicing, and tree adds
info['timing'] = children_s, verify_s), plus info['timing']['commit_s'] (synchronised).  Default off: no extra sync.

Capacity.  The largest chunk of a tree is the target chunk at the last round with d levels
(n = N - 1 - d): it needs N - d + n_nodes(branching[:d]) <= S cache slots, i.e. scratch >= max_d n_nodes - d - 1
(required_scratch).  generate_kv checks this before the first round (check_capacity) instead of failing near the end
of an image.

Graph pre-capture.  prewarm_plan(D, T, branchings, N, ar) lists every adapter graph key
(key, T, W, out_from, width) that generate_kv on these trees (every effective depth d = len .. 1 at the end of the
image, drafter pending 1 or 2, every bucket width) and run_ar_kv can use; prewarm_graphs issues one chunk per planned
key through the same KVRole.dists / append_chunk calls (synthetic tokens, then both caches are reset), so with
graphs=True every capture happens before timing.  kv/test_kv_engine.py part prewarm checks keys_seen <= plan.

Families.  The adapters are kv/llamagen_kv.KVLlamaGen (cond = class label, int) and its subclass
kv/flexar_kv.KVFlexAR (cond = prompt string; slot 0 = the SOS token in the role of the class token; N = 256).  The
only family-specific line here is the condition key (_cond_key: int labels exactly as before, strings kept as
strings); prewarm_graphs needs a condition the adapter can reset to (FlexAR: an encoded prompt).
"""
from __future__ import annotations

import os
import sys
import time

import torch

KV_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KV_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tree as TR  # noqa: E402
import verifiers as VF  # noqa: E402

F64 = torch.float64


def _prod(xs):
    out = 1
    for x in xs:
        out *= int(x)
    return out


def _ancestors(parents):
    """ancestor-or-self matrix [T, T] (bool, CPU) of a forest given parent indices (-1 = root)."""
    T = len(parents)
    M = torch.zeros(T, T, dtype=torch.bool)
    for j in range(T):
        a = j
        while a >= 0:
            M[j, a] = True
            a = parents[a]
    return M


def _is_chain(region):
    """region [T, W] is 'row j sees the region up to its own slot' (the chunk = the last T region slots)."""
    T, Wd = region.shape
    ref = torch.arange(Wd)[None, :] <= (torch.arange(T) + (Wd - T))[:, None]
    return bool(torch.equal(region.cpu(), ref))


class Struct:
    """device tables of one round shape Ks = (K_1, ..., K_d), d >= 1 (cached per (Ks, device))."""

    def __init__(self, Ks, device):
        Ks = tuple(int(k) for k in Ks)
        d = len(Ks)
        assert d >= 1 and all(k >= 1 for k in Ks), Ks
        self.Ks, self.d, self.device = Ks, d, device
        nl = [_prod(Ks[:m]) for m in range(d + 1)]                   # nodes per level, nl[0] = 1 (root)
        off = [0, 0]
        for m in range(1, d + 1):
            off.append(off[-1] + nl[m])                               # off[m] = start of level m in node order
        self.nl, self.off, self.n_nodes = nl, off, off[d + 1]
        stride = [_prod(Ks[m:]) for m in range(d + 1)]
        self.stride = stride
        par, rows, cols, depth = [], [], [], []
        for m in range(1, d + 1):
            for i in range(nl[m]):
                par.append(-1 if m == 1 else off[m - 1] + i // Ks[m - 1])
                rows.append(i * stride[m])
                cols.append(m - 1)
                depth.append(m)
        A = _ancestors(par)                                           # [n_nodes, n_nodes] over node order
        self._A = A
        dv = torch.device(device)
        self.trow = torch.tensor(rows, dtype=torch.long, device=dv)  # target tokens: seqs[:, n:][trow, tcol]
        self.tcol = torch.tensor(cols, dtype=torch.long, device=dv)
        self._depth = depth
        self.dreg, self.dchain = {}, {}
        # Full-target mixture/cascade also need the draft law after each leaf.
        for l in range(1, d + 1):
            reg = A[off[l]:off[l] + nl[l], :off[l] + nl[l]]
            self.dchain[l] = _is_chain(reg)
            self.dreg[l] = reg.to(dv)
        n_leaves = nl[d]
        g = torch.zeros(n_leaves, d + 1, dtype=torch.long)
        for j in range(n_leaves):
            for m in range(1, d + 1):
                g[j, m] = 1 + off[m] + j // stride[m]
        self.gidx = g.to(dv)
        self._treg, self._tpos, self._paths = {}, {}, {}

    def treg(self, npend):
        """target chunk region [npend + n_nodes]^2 (pending chain, then the tree), its chain flag and the relative
        positions (pending -(npend-1)..0, node depth m)."""
        e = self._treg.get(npend)
        if e is None:
            T = npend + self.n_nodes
            R = torch.zeros(T, T, dtype=torch.bool)
            R[:npend, :npend] = torch.ones(npend, npend, dtype=torch.bool).tril()
            R[npend:, :npend] = True
            R[npend:, npend:] = self._A
            rel = list(range(-(npend - 1), 1)) + self._depth
            e = self._treg[npend] = (R.to(self.device), _is_chain(R),
                                     torch.tensor(rel, dtype=torch.long, device=self.device))
        return e

    def path(self, acc):
        """slot offsets (relative to n + 1) of the accepted path for child indices acc, and whether nothing moves."""
        key = tuple(acc)
        e = self._paths.get(key)
        if e is None:
            rel, i = [], 0
            for m, c in enumerate(key, start=1):
                i = c if m == 1 else i * self.Ks[m - 1] + c
                assert 0 <= c < self.Ks[m - 1] and i < self.nl[m], (key, self.Ks)
                rel.append(self.off[m] + i)
            ident = rel == list(range(len(rel)))
            e = self._paths[key] = (torch.tensor(rel, dtype=torch.long, device=self.device), ident)
        return e


_STRUCTS = {}


def structure(Ks, device):
    key = (tuple(int(k) for k in Ks), str(device))
    st = _STRUCTS.get(key)
    if st is None:
        st = _STRUCTS[key] = Struct(Ks, device)
    return st


def n_nodes(Ks):
    """tree nodes of levels 1..len(Ks) (the root excluded)."""
    out, w = 0, 1
    for k in Ks:
        w *= int(k)
        out += w
    return out


def required_scratch(branchings, N):
    """smallest scratch with N - d + n_nodes(br[:d]) <= 1 + N + scratch for every tree and depth d (module docstring)."""
    need = 0
    for br in branchings:
        for d in range(1, min(len(br), N - 1) + 1):
            need = max(need, n_nodes(br[:d]) - d - 1)
    return need


def check_capacity(kv, branching, N):
    for d in range(1, min(len(branching), N - 1) + 1):
        kv_len = N - d + n_nodes(branching[:d])
        if kv_len > kv.S:
            raise ValueError(f"tree {tuple(branching)}: the target chunk at depth {d} needs {kv_len} cache slots > "
                             f"S = {kv.S}; build the adapters with scratch >= "
                             f"{required_scratch([branching], N)} (now {kv.scratch})")


def _round_ns(L, d, N):
    """prefix lengths n of the rounds with effective depth d (d = min(L, N - n - 1))."""
    if d == L:
        return range(0, N - L)                       # n <= N - 1 - L
    return [N - 1 - d]


def prewarm_plan(D, T, branchings, N=None, ar=True):
    """{graph key: (role, call)} of every adapter graph key generate_kv (trees in branchings) and run_ar_kv (ar) can
    use, with one call that reaches it (module docstring).  role 'D' / 'T'; call = (kind, n, Ks, extra):
    ('pend', n, Ks, npend) drafter pending chunk, ('dl', n, Ks, l) drafter level l, ('t', n, Ks, None) target chunk,
    ('t0', n, (), None) target pending only (d = 0), ('ar', i, (), None) AR step i."""
    N = int(N if N is not None else T.N)
    plan = {}

    def add(role, kv, key, Tn, Wd, out_from, kv_len, call):
        gk = (key, Tn, Wd, out_from, kv.graph_width(kv_len))
        plan.setdefault((role, gk), call)

    for br in branchings:
        br = tuple(int(k) for k in br)
        L = len(br)
        for d in range(min(L, N - 1), 0, -1):
            Ks = br[:d]
            st = structure(Ks, T.device)
            for n in _round_ns(L, d, N):
                for npend in ((1,) if n == 0 else (1, 2)):
                    add("D", D.kv, ("pend", npend), npend, npend, npend - 1, n + 1, ("pend", n, Ks, npend))
                for l in range(1, d + 1):
                    Wd = st.off[l] + st.nl[l]
                    add("D", D.kv, ("dl", st.Ks, l), st.nl[l], Wd, 0, n + 1 + Wd, ("dl", n, Ks, l))
                Tn = 1 + st.n_nodes
                add("T", T.kv, ("t", st.Ks, 1), Tn, Tn, 0, n + Tn, ("t", n, Ks, None))
        if N >= 1:
            add("T", T.kv, ("pend", 1), 1, 1, 0, N, ("t0", N - 1, (), None))
            add("D", D.kv, ("pend", 1), 1, 1, 0, N, ("pend", N - 1, (), 1))
    if ar:
        for i in range(N):
            add("T", T.kv, ("pend", 1), 1, 1, 0, i + 1, ("ar", i, (), None))
    return plan


@torch.no_grad()
def prewarm_graphs(D, T, branchings, N=None, ar=True, label=0):
    """issue one chunk per key of prewarm_plan through the engine's own calls (captures every graph before timing
    when graphs=True; in eager mode one forward per key), then reset both roles.  Returns dict(keys, secs, captures,
    capture_failures)."""
    N = int(N if N is not None else T.N)
    plan = prewarm_plan(D, T, branchings, N, ar)
    dev = T.device
    c0 = {r: (r.kv.stats["captures"], r.kv.stats["capture_failures"]) for r in (D, T)}
    t0 = time.perf_counter()
    z = torch.zeros(N + 1, dtype=torch.long, device=dev)
    try:
        D.start(label)
        T.start(label)
    except TypeError as ex:                                          # e.g. FlexAR with the default label 0
        raise TypeError(f"prewarm_graphs: the adapters cannot reset to label {label!r} ({ex}); pass a condition they "
                        f"accept (FlexAR: an encoded prompt string)") from ex
    try:
        for (role, _gk), (kind, n, Ks, extra) in plan.items():
            st = structure(Ks, dev) if Ks else None
            if kind == "pend":
                D.kv.set_committed(n + 1 - extra)
                D._ctx = (n, Ks, st)
                D.dists(z[:n][None], label, from_pos=n)
            elif kind == "dl":
                D.kv.set_committed(n + 1)
                D._ctx = (n, Ks, st)
                D.dists(z[:n + extra][None].expand(st.nl[extra], n + extra), label, from_pos=n + extra)
            elif kind in ("t", "t0"):
                T.kv.set_committed(n)
                T._ctx = (n, Ks, st)
                d = len(Ks)
                rows = st.nl[d] if st is not None else 1
                T.dists(z[:n + d][None].expand(rows, n + d), label, from_pos=n)
            else:                                                    # 'ar': run_ar_kv's step i
                kv = T.kv
                sl = kv.ar[n:n + 1]
                kv.set_committed(n)
                kv.append_chunk(z[:1], sl, sl, n, kv.causal_region(1), causal=True, out_from=0, key=("pend", 1),
                                copy_out=False)
            D._ctx = T._ctx = None
    finally:
        D._ctx = T._ctx = None
        D.start(label)
        T.start(label)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return dict(keys=len(plan), secs=time.perf_counter() - t0,
                captures=sum(r.kv.stats["captures"] - c0[r][0] for r in (D, T)),
                capture_failures=sum(r.kv.stats["capture_failures"] - c0[r][1] for r in (D, T)))


def _cond_key(cond):
    """the condition as the proxies compare it: a prompt string (FlexAR) as is, a class label (LlamaGen) as int."""
    return cond if isinstance(cond, str) else int(cond)


class KVRole:
    """a KVLlamaGen / KVFlexAR seen by tree.run_round as the drafter or the target (dists contract of tree.py)."""

    def __init__(self, kv, role):
        if role not in ("drafter", "target"):
            raise ValueError(role)
        self.kv, self.role = kv, role
        self.V, self.N, self.device, self.size = kv.V, kv.N, kv.device, kv.size
        self.label = None
        self._ctx = None

    def start(self, label):
        self.kv.reset(label)
        self.label = _cond_key(label)

    # ---------------------------------------------------------------- chunks
    def _pending(self, seqs, n):
        """tokens of positions c .. n (the class token at position 0) and their count."""
        kv = self.kv
        c = kv.c
        npend = n + 1 - c
        if npend < 1:
            raise RuntimeError(f"{self.role}: cache holds {c} slots > n + 1 = {n + 1}")
        h = seqs[0]
        tok = torch.cat([h.new_zeros(1), h[:n]]) if c == 0 else h[c - 1:n]
        return tok, npend, c

    def _pending_only(self, seqs, n):
        kv = self.kv
        tok, npend, c = self._pending(seqs, n)
        sl = kv.ar[c:n + 1]
        law = kv.append_chunk(tok, sl, sl, c, kv.causal_region(npend), causal=True, out_from=npend - 1,
                              key=("pend", npend) if npend <= 2 else None)
        kv.set_committed(n + 1)
        return law.view(1, 1, self.V)

    @torch.no_grad()
    def dists(self, seqs, cond, from_pos=0):
        if self._ctx is None:
            raise RuntimeError("KVRole.dists outside run_round_kv")
        if self.label is None or _cond_key(cond) != self.label:
            raise ValueError(f"cond {cond} != started label {self.label}")
        n, Ks, st = self._ctx
        kv = self.kv
        if self.role == "drafter":
            l = int(from_pos) - n
            if not (0 <= l <= len(Ks)) or seqs.shape[1] != n + l:
                raise RuntimeError(f"unexpected drafter call: n={n} from_pos={from_pos} seqs={tuple(seqs.shape)}")
            if l == 0:
                return self._pending_only(seqs, n)
            nl, base = st.nl[l], n + 1 + st.off[l]
            if seqs.shape[0] != nl or kv.c != n + 1:
                raise RuntimeError(f"drafter level {l}: rows {seqs.shape[0]} != {nl} or c {kv.c} != {n + 1}")
            tok = seqs[:, n + l - 1]
            law = kv.append_chunk(tok, kv.ar[base:base + nl], kv.ar[n + l:n + l + 1].expand(nl), n + 1,
                                  st.dreg[l], causal=st.dchain[l], out_from=0, key=("dl", st.Ks, l))
            return law.view(nl, 1, self.V)
        # target
        d = int(seqs.shape[1]) - n
        if int(from_pos) != n or d != len(Ks):
            raise RuntimeError(f"unexpected target call: n={n} from_pos={from_pos} seqs={tuple(seqs.shape)} Ks={Ks}")
        if d == 0:
            return self._pending_only(seqs, n)
        if seqs.shape[0] != st.nl[d]:
            raise RuntimeError(f"target: rows {seqs.shape[0]} != leaves {st.nl[d]}")
        tok_p, npend, c = self._pending(seqs, n)
        R, chain, rel = st.treg(npend)
        tok = torch.cat([tok_p, seqs[:, n:][st.trow, st.tcol]])
        law = kv.append_chunk(tok, kv.ar[c:n + 1 + st.n_nodes], rel + n, c, R, causal=chain, out_from=npend - 1,
                              key=("t", st.Ks, npend) if npend <= 2 else None, copy_out=False)
        kv.set_committed(n + 1)
        return law[st.gidx]                     # [n_leaves, d + 1, V]: a new tensor (graph output buffer not kept)

    def commit(self, acc, n, st):
        a = len(acc) if self.role == "target" else min(len(acc), st.d - 1)
        kv = self.kv
        if kv.c != n + 1:
            raise RuntimeError(f"{self.role}: c = {kv.c} != n + 1 = {n + 1} at commit")
        if a > 0:
            rel, ident = st.path(acc[:a])
            if not ident:
                kv.move(rel + (n + 1), kv.ar[n + 1:n + 1 + a])
        kv.set_committed(n + 1 + a)


def _sync_now(dev, sync):
    if sync and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def run_round_kv(D, T, cond, h, branching, verifier, rng, N, plan_fn=None, node_logs=False, round_mode=None,
                 round_opts=None, phases=False):
    """one round with KV caches: tree.run_round on the proxies D, T (KVRole), then commit.  Returns (tokens, flags,
    info) exactly as tree.run_round (info may carry 'timing' with phases=True)."""
    kind, _s = VF.parse_verifier(verifier)
    if kind == "wrong-deepest":
        raise ValueError("wrong-deepest is not supported by the KV engine (no acc_children)")
    n = int(h.numel())
    d = min(len(branching), N - n - 1)
    Ks = tuple(int(k) for k in branching[:max(d, 0)])
    st = structure(Ks, T.device) if d >= 1 else None
    D._ctx = T._ctx = (n, Ks, st)
    old = TR.TIME_SYNC
    if phases:
        TR.TIME_SYNC = True
    try:
        toks, flags, info = TR.run_round(D, T, cond, h, branching, verifier, rng, N, plan_fn, node_logs, round_mode,
                                         round_opts)
        t0 = _sync_now(T.device, phases)
        if d >= 1:
            acc = list(info["acc_children"])
            if len(acc) != flags.count("a"):
                raise RuntimeError(f"acc_children {acc} vs flags {flags}")
            T.commit(acc, n, st)
            D.commit(acc, n, st)
        if phases:
            info.setdefault("timing", {})["commit_s"] = _sync_now(T.device, True) - t0
    finally:
        TR.TIME_SYNC = old
        D._ctx = T._ctx = None
    info["kv_c"] = (D.kv.c, T.kv.c)
    return toks, flags, info


class _HostTokens:
    """h on the device grown by one pinned non-blocking upload per round (the round has synchronised before its
    tokens are known, so the staging buffer is free again); same values as tree.generate's torch.cat."""

    def __init__(self, N, dev, prefix=None):
        self.dev = dev
        self.buf = torch.zeros(N, dtype=torch.long, device=dev)
        self.n = 0
        self.stage = torch.zeros(64, dtype=torch.long, pin_memory=dev.type == "cuda")
        if prefix is not None:
            p = torch.as_tensor(prefix, dtype=torch.long)
            self.buf[:p.numel()] = p.to(dev)
            self.n = p.numel()

    def add(self, toks):
        k = len(toks)
        if k > self.stage.numel():
            self.stage = torch.zeros(2 * k, dtype=torch.long, pin_memory=self.dev.type == "cuda")
        self.stage[:k] = torch.tensor(toks, dtype=torch.long)
        self.buf[self.n:self.n + k].copy_(self.stage[:k], non_blocking=True)
        self.n += k

    def view(self):
        return self.buf[:self.n]


def generate_kv(D, T, cond, branching, verifier, rng, n_tokens=None, prefix=None, plan_fn=None, node_logs=False,
                progress=None, round_mode=None, round_opts=None, phases=False):
    """tree.generate with KV caches (D, T: KVRole of two KVLlamaGen / KVFlexAR with separate caches).  Returns
    (tokens [N], rounds) like tree.generate (each info also carries 'tokens' and 'flags')."""
    N = int(n_tokens if n_tokens is not None else T.N)
    assert D.V == T.V, (D.V, T.V)
    if D.kv is T.kv:
        raise ValueError("drafter and target need separate KVLlamaGen caches (they may share the module)")
    if N > T.N:
        raise ValueError(f"n_tokens {N} > {T.N}")
    check_capacity(T.kv, branching, N)
    check_capacity(D.kv, branching, N)
    dev = T.device
    D.start(cond)
    T.start(cond)
    H = _HostTokens(N, dev, prefix)
    rounds = []
    while H.n < N:
        toks, flags, info = run_round_kv(D, T, cond, H.view(), branching, verifier, rng, N, plan_fn, node_logs,
                                         round_mode, round_opts, phases)
        info["tokens"], info["flags"] = toks, flags
        rounds.append(info)
        H.add(toks)
        if progress is not None:
            progress(H.view(), rounds)
    assert H.n == N
    return H.view(), rounds


@torch.no_grad()
def run_ar_kv(kv, cond, n_tokens=None, seed=0, sampler="device", rng=None, return_laws=False):
    """AR baseline: the target alone, one token per step through the same adapter (chunk of 1 token at position i,
    plain attention over slots 0..i; with graphs=True one graph for every step).  sampler 'device': inverse CDF on
    the device with uniforms pre-drawn from a device generator (seed), no host synchronisation per token (timing);
    'torchrng': rng.categorical (tree.TorchRNG: same draw as the tree engine's terminal draws; one sync per token).
    return_laws: also return the [N, V] float64 laws (tests).  Returns (tokens [N] on the device, info)."""
    N = int(n_tokens if n_tokens is not None else kv.N)
    dev, V = kv.device, kv.V
    kv.reset(cond)
    out = torch.zeros(N, dtype=torch.long, device=dev)
    tok = torch.zeros(1, dtype=torch.long, device=dev)
    one = kv.causal_region(1)
    if sampler == "device":
        g = torch.Generator(device=dev).manual_seed(int(seed))
        U = torch.rand(N, generator=g, dtype=F64, device=dev)
    elif sampler == "torchrng":
        if rng is None:
            rng = TR.TorchRNG(seed)
    else:
        raise ValueError(sampler)
    laws = [] if return_laws else None
    for i in range(N):
        sl = kv.ar[i:i + 1]
        law = kv.append_chunk(tok, sl, sl, i, one, causal=True, out_from=0, key=("pend", 1), copy_out=False)[0]
        kv.set_committed(i + 1)
        if laws is not None:
            laws.append(law.clone())
        if sampler == "device":
            c = torch.cumsum(law, 0)
            t = torch.searchsorted(c, c[-1:] * U[i:i + 1], right=True).clamp_(max=V - 1)
        else:
            t = torch.tensor([rng.categorical(law)], dtype=torch.long, device=dev)
        out[i:i + 1].copy_(t)
        tok = t
    info = dict(steps=N, sampler=sampler)
    if laws is not None:
        info["laws"] = torch.stack(laws)
    return out, info


def summarize(rounds):
    """tree.summarize plus the KV engine's tokens per target pass (tau)."""
    s = TR.summarize(rounds)
    s["tau"] = s["tokens"] / max(s["target_passes"], 1)
    return s
