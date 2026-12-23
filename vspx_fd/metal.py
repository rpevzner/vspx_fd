# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The time step on Apple graphics: the programs of stencil.py in the Metal dialect, run through MLX.
Gives the same numbers as kernel.Fields, many times faster."""
from __future__ import annotations

import numpy as np

from . import stencil
from .scheme import Grid

DIALECT = """
#define EXP metal::exp
"""


def body(text: str) -> str:
    """MLX looks for the thread's place in the text of a program, so it is written there, not in a macro."""
    return text.replace("COL", "thread_position_in_grid.x").replace("ROW", "thread_position_in_grid.y")


class Fields:
    """Wavefield of one shot on the graphics card; the same interface as kernel.Fields."""

    def __init__(self, g: Grid, source: tuple, field: str):
        import mlx.core as mx
        self.mx, self.g = mx, g
        p = stencil.programs(g, source, field)
        self.p, self.mv, self.ms = p, p.memory_v, p.memory_s
        make = lambda name, inputs, outputs, text: mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs, source=body(text),
            header=DIALECT + p.consts + stencil.HEADER)
        self.velocity = make("fd_velocity", p.inputs_v, p.out_v, p.velocity)
        self.stress = make("fd_stress", p.inputs_s, p.out_s, p.stress)
        self.a = {k: mx.array(getattr(g, k)) for k in ("bx", "bz", "c11", "c13", "c33", "c55")}
        if g.px is not None:
            self.a.update(px=mx.array(g.px), pz=mx.array(g.pz))
        if g.taper is not None:
            self.a["taper"] = mx.array(g.taper)
        for k in ("vx", "vz", "txx", "tzz", "txz", *self.mv, *self.ms):
            self.a[k] = mx.zeros(g.shape, dtype=mx.float32)
        self.count = 0

    def _run(self, program, inputs, outputs):
        mx, (rows, columns) = self.mx, self.g.shape
        made = program(inputs=[self.a[k] for k in inputs], grid=(columns, rows, 1), threadgroup=(16, 16, 1),
                       output_shapes=[self.g.shape] * len(outputs), output_dtypes=[mx.float32] * len(outputs))
        for name, value in zip(outputs, made):
            self.a[name[:-4]] = value

    def step(self, value: float) -> None:
        """One time step; value: what the source adds (already scaled)."""
        self.a["src"] = self.mx.array([value], dtype=self.mx.float32)
        self._run(self.velocity, self.p.inputs_v, self.p.out_v)
        self._run(self.stress, self.p.inputs_s, self.p.out_s)
        self.count += 1
        if self.count % 8 == 0:
            self.settle()

    def settle(self) -> None:
        self.mx.eval(*[self.a[k] for k in ("vx", "vz", "txx", "tzz", "txz", *self.mv, *self.ms)])

    def __getattr__(self, name):
        if name in ("vx", "vz", "txx", "tzz", "txz"):
            return self.a[name]
        raise AttributeError(name)


def strain(xp, v, at, step: int, weights, h: float):
    """Derivative of a velocity at the nodes `at` (flat indices); step: the distance of a neighbour
    along the axis in the flat array. Any array library."""
    flat = v.reshape(-1)
    return sum(float(c) * (flat[at + (k - 1) * step] - flat[at - k * step]) for k, c in enumerate(weights, 1)) / h


def to_numpy(a) -> np.ndarray:
    return np.asarray(a)
