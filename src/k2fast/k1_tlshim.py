"""k1_tlshim: a CPU shim of the small Triton subset that k1_triton.py uses.  NOT Triton.

Part of the non-fused clip-law path (k1_triton.py; SPECTREE_TILT_FUSED=0).  With SPECTREE_TILT_FUSED=1 (the default
and the setting of every experiment in the paper) none of its code is executed.

Purpose: run the Triton SOURCE of k1_triton.py on the CPU (no GPU, no Triton here) with the semantics that the block
emulator k1_emul.py assumes, so that the kernels can be checked BITWISE against the emulator before any GPU run
(K1_SHIM=1).  It catches logic, indexing, masking, buffer-layout and control-flow errors of the
translation; it cannot catch Triton compile errors or Triton-specific typing (fp32 python-float literals, loop-carried
type changes, unsupported constructs) -- those are guarded by the coding rules in k1_triton.py.  The official Triton interpreter is NOT used (it does not reproduce these kernels faithfully).

Semantics: pointers are (flat torch tensor, int64 offsets); masked loads never touch masked lanes and every unmasked
access is bounds-checked (negative or past-the-end offsets raise, instead of torch's wrap-around indexing); tl.sum of
float64 = k1_emul.tsum(.., 'fold') over the reduced axis (the emulator's model of a block reduction); tl.cumsum =
sequential; min / max / integer sums exact; exp / log = torch's; programs run one after another in grid order (so a
kernel that relied on inter-program ordering would still pass here: such kernels are not written -- every program
reads only buffers written by earlier launches, or its own stores after tl.debug_barrier()).
"""
from __future__ import annotations

import itertools
import math
import types

import torch

import k1_emul as KE

_PID = [0, 0, 0]
_GRID = [1, 1, 1]
STATS = {"launches": 0, "programs": 0}


class _Ptr:
    __slots__ = ("buf", "off")

    def __init__(self, buf, off=0):
        self.buf = buf
        self.off = off

    def __add__(self, o):
        return _Ptr(self.buf, self.off + o)

    __radd__ = __add__

    def __sub__(self, o):
        return _Ptr(self.buf, self.off - o)


def _T(x, dtype=None):
    if torch.is_tensor(x):
        return x
    if isinstance(x, bool):
        return torch.tensor(x)
    if isinstance(x, int):
        return torch.tensor(x, dtype=dtype or torch.int32)
    if isinstance(x, float):
        return torch.tensor(x, dtype=dtype or torch.float32)
    raise TypeError(type(x))


def _offs(ptr):
    off = ptr.off
    if not torch.is_tensor(off):
        off = torch.tensor(int(off), dtype=torch.int64)
    return off.to(torch.int64)


def _check(buf, off):
    if off.numel() and (int(off.min()) < 0 or int(off.max()) >= buf.numel()):
        raise IndexError(f"shim: access out of bounds: [{int(off.min())}, {int(off.max())}] of {buf.numel()}")


def _mk_tl():
    tl = types.ModuleType("tl_shim")
    tl.float64, tl.float32, tl.int64, tl.int32, tl.int1 = torch.float64, torch.float32, torch.int64, torch.int32, \
        torch.bool

    def constexpr(x=None):
        return x
    tl.constexpr = constexpr

    def program_id(axis):
        return torch.tensor(_PID[axis], dtype=torch.int32)
    tl.program_id = program_id

    def num_programs(axis):
        return torch.tensor(_GRID[axis], dtype=torch.int32)
    tl.num_programs = num_programs

    def arange(a, b):
        n = b - a
        if n <= 0 or n & (n - 1):
            raise ValueError(f"shim: tl.arange length {n} is not a power of 2")
        return torch.arange(a, b, dtype=torch.int32)
    tl.arange = arange

    def full(shape, value, dtype):
        return torch.full(tuple(shape), value, dtype=dtype)
    tl.full = full

    def zeros(shape, dtype):
        return torch.zeros(tuple(shape), dtype=dtype)
    tl.zeros = zeros

    def cast(x, dtype, bitcast=False):
        x = _T(x)
        if bitcast:
            if x.element_size() != torch.empty((), dtype=dtype).element_size():
                raise TypeError("shim: bitcast between different widths")
            return x.reshape(-1).contiguous().view(dtype).reshape(x.shape)
        return x.to(dtype)
    tl.cast = cast

    def load(ptr, mask=None, other=None):
        off = _offs(ptr)
        buf = ptr.buf
        if mask is None:
            _check(buf, off.reshape(-1))
            return buf[off]
        mask = _T(mask).to(torch.bool)
        off, mask = torch.broadcast_tensors(off, mask)
        _check(buf, off[mask])
        v = buf[torch.where(mask, off, torch.zeros((), dtype=torch.int64))]
        o = torch.as_tensor(0 if other is None else other, dtype=buf.dtype)
        return torch.where(mask, v, o)
    tl.load = load

    def store(ptr, val, mask=None):
        off = _offs(ptr)
        buf = ptr.buf
        val = _T(val).to(buf.dtype)
        off, val = torch.broadcast_tensors(off, val)
        if mask is not None:
            mask = torch.broadcast_to(_T(mask).to(torch.bool), off.shape)
            off, val = off[mask], val[mask]
        else:
            off, val = off.reshape(-1), val.reshape(-1)
        _check(buf, off)
        buf[off] = val
    tl.store = store

    def where(c, a, b):
        c = _T(c).to(torch.bool)
        if not torch.is_tensor(a) and not torch.is_tensor(b):
            a, b = _T(a), _T(b)
        elif not torch.is_tensor(a):
            a = torch.as_tensor(a, dtype=b.dtype if (isinstance(a, float) or b.dtype.is_floating_point)
                                else b.dtype)
        elif not torch.is_tensor(b):
            b = torch.as_tensor(b, dtype=a.dtype)
        return torch.where(c, a, b)
    tl.where = where

    def _red_axis(x, axis):
        x = _T(x)
        if axis is None:
            x = x.reshape(-1)
            axis = 0
        n = x.shape[axis]
        if n & (n - 1):
            raise ValueError(f"shim: reduction over a non power-of-2 axis ({n})")
        return x, axis

    def sum_(x, axis=None):
        x, axis = _red_axis(x, axis)
        if x.dtype == torch.bool:
            x = x.to(torch.int32)
        if x.dtype.is_floating_point:
            return KE.tsum(x.movedim(axis, -1), "fold").to(x.dtype)
        return x.sum(axis).to(x.dtype)
    tl.sum = sum_

    def max_(x, axis=None):
        x, axis = _red_axis(x, axis)
        return x.amax(axis)
    tl.max = max_

    def min_(x, axis=None):
        x, axis = _red_axis(x, axis)
        return x.amin(axis)
    tl.min = min_

    def cumsum(x, axis=0):
        x = _T(x)
        return torch.cumsum(x, axis).to(x.dtype)
    tl.cumsum = cumsum

    def _pair(a, b):
        if not torch.is_tensor(a):
            a = torch.as_tensor(a, dtype=b.dtype)
        if not torch.is_tensor(b):
            b = torch.as_tensor(b, dtype=a.dtype)
        return a, b

    def maximum(a, b):
        return torch.maximum(*_pair(a, b))
    tl.maximum = maximum

    def minimum(a, b):
        return torch.minimum(*_pair(a, b))
    tl.minimum = minimum

    tl.abs = lambda x: torch.abs(_T(x))
    tl.exp = lambda x: torch.exp(_T(x))
    tl.log = lambda x: torch.log(_T(x))
    tl.static_range = range

    def debug_barrier():
        return None
    tl.debug_barrier = debug_barrier
    return tl


tl = _mk_tl()


class _Kernel:
    def __init__(self, fn, opts):
        self.fn = fn
        self.opts = opts
        self.__name__ = fn.__name__

    def __call__(self, *a, **k):                         # device-function call from another kernel
        return self.fn(*a, **k)

    def __getitem__(self, grid):
        grid = tuple(int(g) for g in grid)

        def launch(*args, **kw):
            for k in ("num_warps", "num_stages", "enable_fp_fusion"):
                kw.pop(k, None)
            conv = []
            for a in args:
                if torch.is_tensor(a):
                    if not a.is_contiguous():
                        raise ValueError(f"shim: non-contiguous tensor argument to {self.__name__}")
                    conv.append(_Ptr(a.reshape(-1)))
                else:
                    conv.append(a)
            STATS["launches"] += 1
            g3 = list(grid) + [1] * (3 - len(grid))
            _GRID[:] = g3
            for pid in itertools.product(*[range(g) for g in g3]):
                _PID[:] = list(pid)
                STATS["programs"] += 1
                self.fn(*conv, **kw)
        return launch


def _jit(fn=None, **opts):
    if fn is None:
        return lambda f: _Kernel(f, opts)
    return _Kernel(fn, opts)


triton = types.ModuleType("triton_shim")
triton.jit = _jit
triton.cdiv = lambda a, b: -(-int(a) // int(b))
triton.language = tl
SHIM = True
_ = math
