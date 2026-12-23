# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The time step on NVIDIA graphics: the programs of stencil.py in the CUDA dialect, run through CuPy.
The same numbers as kernel.Fields and metal.Fields.

source() gives the whole text of the two programs; tests compile it for the processor too, so that what
the card would run is checked without a card."""
from __future__ import annotations

import numpy as np

from . import stencil
from .scheme import Grid

DIALECT = """
#define EXP expf
#define COL ((int)(blockIdx.x * blockDim.x + threadIdx.x))
#define ROW ((int)(blockIdx.y * blockDim.y + threadIdx.y))
"""
BLOCK = (16, 16, 1)


def signature(name: str, inputs: list, outputs: list) -> str:
    args = [f"const float* __restrict__ {k}" for k in inputs] + [f"float* __restrict__ {k}" for k in outputs]
    return f'extern "C" __global__ void {name}({", ".join(args)})'


def source(p: stencil.Programs) -> str:
    """Both programs as one CUDA text."""
    return (DIALECT + p.consts + stencil.HEADER
            + signature("fd_velocity", p.inputs_v, p.out_v) + " {" + p.velocity + "}\n"
            + signature("fd_stress", p.inputs_s, p.out_s) + " {" + p.stress + "}\n")


class Fields:
    """Wavefield of one shot on an NVIDIA card; the same interface as kernel.Fields."""

    def __init__(self, g: Grid, source_at: tuple, field: str):
        import cupy as cp
        self.cp, self.g = cp, g
        p = stencil.programs(g, source_at, field)
        self.p, self.mv, self.ms = p, p.memory_v, p.memory_s
        module = cp.RawModule(code=source(p), options=("--use_fast_math",))
        self.velocity, self.stress = module.get_function("fd_velocity"), module.get_function("fd_stress")
        self.a = {k: cp.asarray(getattr(g, k), dtype=cp.float32) for k in ("bx", "bz", "c11", "c13", "c33", "c55")}
        if g.px is not None:
            self.a.update(px=cp.asarray(g.px, dtype=cp.float32), pz=cp.asarray(g.pz, dtype=cp.float32))
        if g.taper is not None:
            self.a["taper"] = cp.asarray(g.taper, dtype=cp.float32)
        for k in ("vx", "vz", "txx", "tzz", "txz", *self.mv, *self.ms):
            self.a[k] = cp.zeros(g.shape, dtype=cp.float32)
            self.a[k + "_new"] = cp.zeros(g.shape, dtype=cp.float32)
        rows, columns = g.shape
        self.blocks = ((columns + BLOCK[0] - 1) // BLOCK[0], (rows + BLOCK[1] - 1) // BLOCK[1], 1)

    def _run(self, program, inputs, outputs):
        program(self.blocks, BLOCK, tuple(self.a[k] for k in (*inputs, *outputs)))
        for name in outputs:  # the new values become the current ones; the old arrays are written next time
            self.a[name[:-4]], self.a[name] = self.a[name], self.a[name[:-4]]

    def step(self, value: float) -> None:
        """One time step; value: what the source adds (already scaled)."""
        self.a["src"] = self.cp.asarray([value], dtype=self.cp.float32)
        self._run(self.velocity, self.p.inputs_v, self.p.out_v)
        self._run(self.stress, self.p.inputs_s, self.p.out_s)

    def __getattr__(self, name):
        if name in ("vx", "vz", "txx", "tzz", "txz"):
            return self.a[name]
        raise AttributeError(name)


def to_numpy(a) -> np.ndarray:
    return a.get() if hasattr(a, "get") else np.asarray(a)
