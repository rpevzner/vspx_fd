# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The media, frames and sources on which every graphics card is compared with numpy."""
import numpy as np

from vspx_fd import scheme

CASES = {
    "free surface": dict(free=True),
    "C-PML": dict(),
    "M-PML": dict(absorb="M-PML", cross=0.5),
    "damping": dict(absorb="Damping", frame=30),
    "order 2": dict(order=2),
    "order 8, free surface": dict(free=True, order=8),
    "order 12": dict(order=12),
    "vertical force": dict(free=True, source="Vertical force"),
    "horizontal force": dict(source="Horizontal force"),
    "fluid": dict(vs=0.0),
    "VTI": dict(vti=True),
    "not square": dict(free=True, columns=171),
}
FIELD = {"Explosive": "t", "Vertical force": "vz", "Horizontal force": "vx"}


def grid(rows=120, columns=120, h=2.5, dt=3e-4, f0=40.0, source="Explosive", vs=1150.0, vti=False, **more):
    """Two layers, the faster one below. Returns the grid, the kind of the source, cell, step, frequency."""
    shape = rows, columns
    vp = np.full(shape, 2000.0)
    vp[70:] = 2600.0
    thomsen = dict(epsilon=np.full(shape, 0.2), delta=np.full(shape, 0.1)) if vti else {}
    g = scheme.prepare(vp, np.full(shape, vs), np.full(shape, 2000.0), h, dt, frequency=f0,
                       **{"absorb": "C-PML", "free": False, **thomsen, **more})
    return g, source, h, dt, f0
