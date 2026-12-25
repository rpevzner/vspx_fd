# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The time loop, written once for numpy and for arrays of a graphics card.

    simulate(grid, wavelet, source, receivers, ...) -> {component: (receivers, samples)}
"""
from __future__ import annotations

import numpy as np

from .scheme import Grid

COMPONENTS = ("vz", "vx", "p", "ezz", "exx")
SOURCES = ("Explosive", "Vertical force", "Horizontal force")


def backend(name: str = "auto"):
    """The array library: 'numpy', 'mlx' (Apple graphics), 'cuda' (NVIDIA graphics, through CuPy), or
    'auto' for the fastest present."""
    if name in ("auto", "mlx"):
        try:
            import mlx.core as mx
            return "mlx", mx
        except ImportError:
            if name == "mlx":
                raise ValueError("The MLX library is not installed") from None
    if name in ("auto", "cuda"):
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("no card")
            return "cuda", cp
        except Exception:  # no CuPy, or no card or driver
            if name == "cuda":
                raise ValueError("CUDA is not available: it needs an NVIDIA card with its driver, and CuPy for its CUDA") from None
    if name in ("auto", "numpy"):
        return "numpy", np
    raise ValueError(f"There is no backend '{name}'")


class Fields:
    """Wavefield of one shot and its step forward."""

    def __init__(self, g: Grid, xp, kind: str):
        self.g, self.xp, self.kind = g, xp, kind
        to = (lambda a: xp.asarray(a)) if kind in ("mlx", "cuda") else (lambda a: a)
        self.c = {k: to(getattr(g, k)) for k in ("bx", "bz", "c11", "c13", "c33", "c55")}
        self.pml = {k: (to(a), to(b)) for k, (a, b) in g.pml.items()}
        self.taper = None if g.taper is None else to(g.taper)
        zeros = lambda: xp.zeros(g.shape, dtype=xp.float32)
        self.vx, self.vz, self.txx, self.tzz, self.txz = (zeros() for _ in range(5))
        self.memory = {k: zeros() for k in ("txx_x", "txz_z", "txz_x", "tzz_z", "vx_x", "vz_z", "vx_z", "vz_x")} \
            if g.pml else {}
        self.w = [float(c) for c in g.weights]
        up = np.arange(1, g.n + 1)
        self.image = (to(g.top - up), to(g.top + up), to(g.top + up - 1)) if g.free else None

    def d(self, f, axis: int, forward: bool):
        """Derivative times h: forward, at the half node after each node; else at the half node before."""
        roll, out = self.xp.roll, None
        for k, c in enumerate(self.w, 1):
            part = (roll(f, -k, axis) - roll(f, k - 1, axis)) if forward else (roll(f, 1 - k, axis) - roll(f, k, axis))
            out = c * part if out is None else out + c * part
        return out

    def absorbed(self, name: str, where: str, value):
        """The derivative inside the perfectly matched layer."""
        if not self.pml:
            return value
        a, b = self.pml[where]
        self.memory[name] = b * self.memory[name] + a * value
        return value + self.memory[name]

    def step(self, force=None):
        """One time step. force: (field name, row, column, value) added in the middle of it.
        Returns the derivatives of the velocities along X and Z at the nodes (strain rates times h)."""
        c, d, pml = self.c, self.d, self.absorbed
        self.vx = self.vx + c["bx"] * (pml("txx_x", "xh", d(self.txx, 1, True)) + pml("txz_z", "zi", d(self.txz, 0, False)))
        self.vz = self.vz + c["bz"] * (pml("txz_x", "xi", d(self.txz, 1, False)) + pml("tzz_z", "zh", d(self.tzz, 0, True)))
        if force and force[0] in ("vx", "vz"):
            self.add(*force)
        if self.taper is not None:
            self.vx, self.vz = self.vx * self.taper, self.vz * self.taper
        ex = pml("vx_x", "xi", d(self.vx, 1, False))
        ez = pml("vz_z", "zi", d(self.vz, 0, False))
        self.txx = self.txx + c["c11"] * ex + c["c13"] * ez
        self.tzz = self.tzz + c["c13"] * ex + c["c33"] * ez
        self.txz = self.txz + c["c55"] * (pml("vx_z", "zh", d(self.vx, 0, True)) + pml("vz_x", "xh", d(self.vz, 1, True)))
        if force and force[0] == "t":
            self.add("txx", force[1], force[2], -force[3])
            self.add("tzz", force[1], force[2], -force[3])
        if self.image:
            above, below, below_half = self.image
            self.tzz[above] = -self.tzz[below]
            self.txz[above] = -self.txz[below_half]
        if self.taper is not None:
            for name in ("txx", "tzz", "txz"):
                setattr(self, name, getattr(self, name) * self.taper)
        if self.kind == "mlx":
            self.xp.eval(self.vx, self.vz, self.txx, self.tzz, self.txz, *self.memory.values())
        return ex, ez

    def add(self, name: str, row: int, column: int, value: float) -> None:
        f = getattr(self, name)
        f[row, column] = f[row, column] + value


def simulate(g: Grid, h: float, dt: float, wavelet: np.ndarray, source: tuple, receivers: np.ndarray, *,
             kind: str = "Explosive", components=("vz",), every: int = 1, engine: str = "auto",
             report=None, rho_source: float = 1.0) -> dict:
    """source: (row, column) of the model grid; receivers: (n, 2) rows and columns of the model grid.
    Returns the traces of every component at every `every`-th step.
    Velocities are averaged to the nodes, so all components belong to the same points."""
    name, xp = backend(engine)
    field = {"Explosive": "t", "Vertical force": "vz", "Horizontal force": "vx"}[kind]
    sr, sc = int(source[0]) + g.top, int(source[1])
    fast = name in ("mlx", "cuda")
    from . import metal  # strain() at receivers, for any array library
    if name == "mlx":
        f = metal.Fields(g, (sr, sc), field)
    elif name == "cuda":
        from . import cuda
        f = cuda.Fields(g, (sr, sc), field)
    else:
        f = Fields(g, xp, name)
    rows, columns = np.asarray(receivers, np.intp).T + [[g.top], [0]]
    if rows.min() < g.top + g.free or rows.max() >= g.shape[0] - g.n or columns.min() < 1 \
            or columns.max() >= g.shape[1] - g.n:
        raise ValueError("A receiver is outside the grid or on the free surface")
    flat = lambda r, c: r * g.shape[1] + c
    at, up, left = (xp.array(a) if fast else a for a in
                    (flat(rows, columns), flat(rows - 1, columns), flat(rows, columns - 1)))
    if field == "t":  # an explosion of moment M = wavelet (Aki and Richards): the stress at the source gets -M,
        # its change at every step; step() subtracts the value. SOFI2D adds +M: the opposite sign
        wavelet = np.gradient(np.asarray(wavelet, np.float64))
        scale = 1.0 / h ** 2  # the same source in a finer grid gives the same wave
    else:  # a force: into the velocity through the density
        scale = dt / h ** 2 / rho_source
    take = lambda a, i: a.reshape(-1)[i]
    # sigma_yy of plane strain is lambda (e_xx + e_zz): -(txx + tyy + tzz) / 3 = mean * -(txx + tzz)
    c11, c55 = np.asarray(g.c11)[rows, columns], np.asarray(g.c55)[rows, columns]
    mean = (3 * c11 - 4 * c55) / (6 * c11 - 6 * c55)
    mean = xp.array(mean.astype(np.float32)) if fast else mean.astype(np.float32)
    out = {k: [] for k in components}
    steps = len(wavelet)
    for n in range(steps):
        value = float(wavelet[n]) * scale
        if fast:
            f.step(value)
            ex = ez = None
        else:
            ex, ez = f.step((field, sr, sc, value))
        if (n + 1) % every == 0:
            for k in components:
                if k == "vz":
                    v = 0.5 * (take(f.vz, at) + take(f.vz, up))
                elif k == "vx":
                    v = 0.5 * (take(f.vx, at) + take(f.vx, left))
                elif k == "p":  # the mean stress of plane strain, as SOFI2D: the pressure itself in a fluid
                    v = mean * -(take(f.txx, at) + take(f.tzz, at))
                elif k == "ezz":
                    v = metal.strain(xp, f.vz, at, g.shape[1], g.weights, h) if fast else take(ez, at) / h
                elif k == "exx":
                    v = metal.strain(xp, f.vx, at, 1, g.weights, h) if fast else take(ex, at) / h
                else:
                    raise ValueError(f"There is no component '{k}'")
                out[k].append(v)
            if name == "mlx" and len(out[components[0]]) % 64 == 0:
                xp.eval(*[v[-1] for v in out.values()])
        if report and (n + 1) % max(steps // 200, 1) == 0:
            report(n + 1, steps)
    host = (lambda a: a.get()) if name == "cuda" else np.asarray
    return {k: (np.asarray(host(xp.stack(v))).T if v else np.zeros((len(rows), 0))).astype(np.float32)
            for k, v in out.items()}  # (receivers, samples)
