# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The scheme: operators, properties at the staggered nodes, absorbing frames, the wavelet.

Everything here is prepared once with numpy, in double precision; the time loop is in kernel.py.

The grid. Rows go down (Z), columns to the right (X), the cell is h by h.
    txx, tzz   at (i, j)
    vx         at (i, j + 1/2)
    vz         at (i + 1/2, j)
    txz        at (i + 1/2, j + 1/2)
Velocity-stress scheme of Virieux (1986) with the longer operators of Levander (1988).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def taylor(n: int) -> np.ndarray:
    """Weights c_k of the first derivative between the nodes, accurate to the order 2n:
    f'(x) = sum c_k (f(x + (k - 1/2) h) - f(x - (k - 1/2) h)) / h."""
    k = 2.0 * np.arange(1, n + 1) - 1
    rhs = np.zeros(n)
    rhs[0] = 1.0
    return np.linalg.solve(np.array([k ** (2 * m + 1) for m in range(n)]), rhs)


def ricker(steps: int, dt: float, frequency: float) -> np.ndarray:
    """Ricker wavelet, the largest 1.5 periods after the start."""
    a = (np.pi * frequency * (np.arange(steps) * dt - 1.5 / frequency)) ** 2
    return (1 - 2 * a) * np.exp(-a)


# What the wavelet is, by the kind of source, and its unit (per metre along the line, as the model is 2D)
SIGNATURES = {"Explosive": ("Moment", "Moment rate"), "Vertical force": ("Force",), "Horizontal force": ("Force",)}
UNITS = {"Moment": "N·m/m", "Moment rate": "N·m/(m·s)", "Force": "N/m"}


def signature(wavelet: np.ndarray, dt: float, source: str, given: str = "") -> np.ndarray:
    """The wavelet as the scheme takes it: the moment of an explosion, the force of a force.
    given: what the wavelet is (SIGNATURES); empty: the first of its source. A moment rate is integrated."""
    kinds = SIGNATURES.get(source)
    if kinds is None:
        raise ValueError(f"There is no source '{source}'")
    given = given or kinds[0]
    if given not in kinds:
        raise ValueError(f"A source '{source}' takes a wavelet of {' or '.join(kinds)}, not of '{given}'")
    w = np.asarray(wavelet, np.float64)
    if given == "Moment rate":
        return np.cumsum(w) * dt
    return w


@dataclass
class Grid:
    """What the time loop needs, on the padded grid, as float32."""
    shape: tuple  # padded (rows, columns)
    top: int  # padded rows above the first row of the model
    n: int  # half length of the operator
    weights: np.ndarray
    bx: np.ndarray  # dt / (h rho) at vx
    bz: np.ndarray  # at vz
    c11: np.ndarray  # stiffness times dt / h at txx, tzz
    c13: np.ndarray
    c33: np.ndarray
    c55: np.ndarray  # at txz
    pml: dict  # name -> (a, b) of the memory variables; empty without C-PML
    taper: np.ndarray | None  # the damping frame
    free: bool
    px: np.ndarray | None = None  # (4, columns): damping at the nodes and between them, then the same for alpha
    pz: np.ndarray | None = None  # (4, rows)
    share: float = 0.0  # damping across, as a share of the damping along
    dt: float = 0.0


def _between(a: np.ndarray, axis: int) -> np.ndarray:
    return 0.5 * (a + np.roll(a, -1, axis))


def _distance(n: int, low, high, frame: int, half: bool) -> np.ndarray:
    """How deep a node is in the frame, 0 inside the model to 1 at the outer edge."""
    at = np.arange(n) + (0.5 if half else 0.0)
    d = np.zeros(n)
    if low is not None:
        d = np.maximum(d, (low - at) / frame)
    if high is not None:
        d = np.maximum(d, (at - high) / frame)
    return np.clip(d, 0.0, 1.0)


def prepare(vp, vs, rho, h: float, dt: float, *, order: int = 4, frame: int = 20, absorb: str = "C-PML",
            free: bool = True, frequency: float = 40.0, epsilon=None, delta=None, cross: float = 0.0,
            reflection: float = 1e-4, power: float = 2.0, damping: float = 8.0) -> Grid:
    """vp, vs, rho: (rows, columns) in m/s and kg/m3; vs may be zero (a fluid).
    epsilon, delta: Thomsen parameters of a medium with a vertical axis of symmetry.
    absorb: 'C-PML' (Komatitsch and Martin, 2007), 'M-PML' (the same with damping across,
    Meza-Fajardo and Papageorgiou, 2008; cross = its share), 'Damping' (Cerjan et al., 1985).
    free: the first row of the model is a free surface, by the images of Levander (1988)."""
    vp, vs, rho = (np.asarray(a, np.float64) for a in (vp, vs, rho))
    if order % 2 or order < 2:
        raise ValueError("The order of the operator is an even number, 2 or more")
    n = order // 2
    nz, nx = vp.shape
    if min(nz, nx) < 2 * frame + 2 * n:
        raise ValueError("The grid is smaller than its absorbing frame")
    c33, c55 = rho * vp ** 2, rho * vs ** 2
    e = np.zeros_like(vp) if epsilon is None else np.asarray(epsilon, np.float64)
    d = np.zeros_like(vp) if delta is None else np.asarray(delta, np.float64)
    c11 = c33 * (1 + 2 * e)
    c13 = np.sqrt(np.maximum((c33 - c55) * (c33 * (1 + 2 * d) - c55), 0.0)) - c55
    top = n if free else 0
    pad = ((top, n), (0, n))  # rows above for the images of the free surface; dead rows and columns at the seams
    zero = lambda a: np.pad(a, pad)
    c11, c13, c33, c55 = map(zero, (c11, c13, c33, c55))
    light = zero(1.0 / rho)  # nothing moves above the free surface: only the stresses are imaged there
    with np.errstate(divide="ignore"):
        heavy = np.where(light > 0, 1.0 / np.where(light > 0, light, 1.0), 0.0)
        soft = np.where(c55 > 0, 1.0 / np.where(c55 > 0, c55, 1.0), np.inf)
    mean = lambda a, axis: np.where((a > 0) & (np.roll(a, -1, axis) > 0), _between(a, axis), 0.0)
    rx, rz = mean(heavy, 1), mean(heavy, 0)
    bx = np.where(rx > 0, dt / h / np.where(rx > 0, rx, 1.0), 0.0)
    bz = np.where(rz > 0, dt / h / np.where(rz > 0, rz, 1.0), 0.0)
    four = _between(_between(soft, 0), 1)
    c55 = np.where(np.isfinite(four), 1.0 / np.where(np.isfinite(four), four, 1.0), 0.0)
    if free:
        with np.errstate(divide="ignore", invalid="ignore"):
            c11[top] -= np.where(c33[top] > 0, c13[top] ** 2 / c33[top], 0.0)
        c13[top] = 0.0
        c33[top] = 0.0
    rows, columns = c11.shape
    # depth in the frame, at the nodes and between them
    xs = [_distance(columns, frame, nx - 1 - frame, frame, half) for half in (False, True)]
    zs = [_distance(rows, None if free else frame, top + nz - 1 - frame, frame, half) for half in (False, True)]
    pml, taper, px, pz, share = {}, None, None, None, 0.0
    if absorb in ("C-PML", "M-PML"):
        share = cross if absorb == "M-PML" else 0.0
        d0 = -(power + 1) * float(vp.max()) * np.log(reflection) / (2 * frame * h)
        px, pz = (np.array([d0 * a[0] ** power, d0 * a[1] ** power, np.pi * frequency * (1 - a[0]),
                            np.pi * frequency * (1 - a[1])], np.float32) for a in (xs, zs))

        def pair(own, other, axis):
            damp, alpha = (a[None, :] if axis == 1 else a[:, None] for a in own)
            if share:
                damp = damp + share * (other[:, None] if axis == 1 else other[None, :])
            b = np.exp(-(damp + alpha) * dt)
            a = np.where(damp > 0, damp / np.where(damp > 0, damp + alpha, 1.0) * (b - 1), 0.0)
            return a.astype(np.float32), (b * np.ones_like(a)).astype(np.float32)
        for name, half in (("xi", 0), ("xh", 1)):
            pml[name] = pair((px[half].astype(np.float64), px[2 + half].astype(np.float64)), pz[0].astype(np.float64), 1)
        for name, half in (("zi", 0), ("zh", 1)):
            pml[name] = pair((pz[half].astype(np.float64), pz[2 + half].astype(np.float64)), px[0].astype(np.float64), 0)
    elif absorb == "Damping":
        rate = np.log(1 - damping / 100)
        taper = (np.exp(rate * zs[0] ** 2)[:, None] * np.exp(rate * xs[0] ** 2)[None, :]).astype(np.float32)
    else:
        raise ValueError(f"There is no absorbing frame '{absorb}'")
    f = lambda a: np.ascontiguousarray(a, np.float32)
    k = dt / h
    return Grid((rows, columns), top, n, taylor(n).astype(np.float32), f(bx), f(bz), f(c11 * k), f(c13 * k),
                f(c33 * k), f(c55 * k), pml, taper, free, px, pz, float(share), float(dt))
