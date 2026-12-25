# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""Run as a program:  python -m vspx_fd job.json      (the built engine: vspx_fd job.json)
                     python -m vspx_fd --check       a small job, to see that the engine runs here
                     python -m vspx_fd --version

job.json, next to the file of the model:
    model       file .npz with vp, vs, rho (rows, columns) in m/s and kg/m3; epsilon, delta if any
    dx, dt      cell in m, time step in s
    steps       time steps; every: every which step is written
    order, frame, absorb ("C-PML", "M-PML", "Damping"), cross, free_surface
    frequency   Hz: the absorbing frame is tuned to it; without "wavelet", a Ricker of it, the largest
                1.5 periods after the start
    wavelet     (optional) file .npy with the source wavelet, one value per time step from step 0;
                after its end, zeros
    signature   what the wavelet is: for "Explosive" "Moment" (N·m/m, the default) or "Moment rate"
                (N·m/(m·s), integrated); for a force "Force" (N/m). A positive moment is an expansion
                (Aki and Richards): far from it the pressure is the second derivative of the moment
    source      "Explosive", "Vertical force" or "Horizontal force"; sources: [[x, z], ...] in m
                from the corner of the grid, the first node is at (dx, dx); every source is a shot
    receivers   [[x, z], ...]
    components  of "vz", "vx", "p", "ezz", "exx"
    engine      "auto", "mlx", "cuda" or "numpy"
Writes shot1.npz, shot2.npz, ... with an array (receivers, samples) per component.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import __version__, kernel, scheme


def check() -> int:
    """A small job in a homogeneous model: the record must be finite and not empty."""
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        n, h = 120, 5.0
        np.savez(Path(folder) / "model.npz", vp=np.full((n, n), 2000.0), vs=np.full((n, n), 1100.0),
                 rho=np.full((n, n), 2200.0))
        job = dict(model="model.npz", dx=h, dt=0.0008, steps=300, every=1, order=4, frame=20, absorb="C-PML",
                   cross=0.0, free_surface=False, frequency=25.0, source="Explosive", sources=[[300.0, 300.0]],
                   receivers=[[x, 200.0] for x in (100.0, 300.0, 500.0)], components=["vz", "p"], engine="auto")
        (Path(folder) / "job.json").write_text(json.dumps(job), encoding="utf-8")
        if main([str(Path(folder) / "job.json")]) != 0:
            return 1
        got = dict(np.load(Path(folder) / "shot1.npz"))
    if not all(np.isfinite(a).all() and np.abs(a).max() > 0 for a in got.values()):
        print("check: the record is empty or not finite")
        return 1
    print("check: ok")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--version"]:
        print(f"vspx_fd {__version__}")
        return 0
    if argv == ["--check"]:
        return check()
    if len(argv) != 1:
        print(__doc__)
        return 2
    file = Path(argv[0])
    job = json.loads(file.read_text(encoding="utf-8"))
    model = np.load(file.parent / job["model"])
    h, dt = float(job["dx"]), float(job["dt"])
    vp, vs, rho = (model[k] for k in ("vp", "vs", "rho"))
    limit = h / (np.abs(scheme.taylor(job["order"] // 2)).sum() * np.sqrt(2) * float(vp.max()))
    if dt > limit:
        print(f"ERROR: the time step {dt:g} s is longer than the stable {limit:g} s")
        return 1
    g = scheme.prepare(vp, vs, rho, h, dt, order=job["order"], frame=job["frame"], absorb=job["absorb"],
                       free=job["free_surface"], frequency=job["frequency"], cross=job.get("cross", 0.0),
                       epsilon=model["epsilon"] if "epsilon" in model else None,
                       delta=model["delta"] if "delta" in model else None)
    node = lambda points: np.rint(np.asarray(points, float)[:, ::-1] / h).astype(int) - 1  # rows, columns
    sources, receivers = node(job["sources"]), node(job["receivers"])
    name, _ = kernel.backend(job.get("engine", "auto"))
    print(f"vspx_fd {__version__}, {name}: grid {vp.shape[1]} x {vp.shape[0]}, {job['steps']} steps, "
          f"{len(sources)} shots", flush=True)
    if job.get("wavelet"):
        given = np.load(file.parent / job["wavelet"]).astype(np.float64).ravel()[:job["steps"]]
        wavelet = np.zeros(job["steps"])
        wavelet[:len(given)] = given
    else:
        wavelet = scheme.ricker(job["steps"], dt, job["frequency"])
    try:
        wavelet = scheme.signature(wavelet, dt, job["source"], job.get("signature", ""))
    except ValueError as e:
        print(f"ERROR: {e}")
        return 1
    for k, s in enumerate(sources, 1):
        say = lambda n, of: print(f"shot {k} of {len(sources)}: step {n} of {of}", flush=True)
        out = kernel.simulate(g, h, dt, wavelet, s, receivers, kind=job["source"], components=job["components"],
                              every=job["every"], engine=name, report=say, rho_source=float(rho[s[0], s[1]]))
        if not all(np.isfinite(a).all() for a in out.values()):
            print(f"ERROR: shot {k}: the computation is unstable")
            return 1
        np.savez(file.parent / f"shot{k}.npz", **out)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
