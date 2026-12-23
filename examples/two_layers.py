# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""A zero-offset VSP over two layers: write the model and the job, run the engine, show the record.

    python examples/two_layers.py [folder]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "two_layers")
folder.mkdir(exist_ok=True)
dx, nx, nz = 2.0, 300, 400                     # 600 m by 800 m
z = np.arange(nz)[:, None] * dx + np.zeros((1, nx))
vp = np.where(z < 400, 2000.0, 3000.0)
vs = vp / 1.8
rho = np.where(z < 400, 2100.0, 2400.0)
np.savez(folder / "model.npz", vp=vp.astype(np.float32), vs=vs.astype(np.float32),
         rho=rho.astype(np.float32))
job = {"model": "model.npz", "dx": dx, "dt": 0.0002, "steps": 3000, "every": 5, "order": 4,
       "frame": 30, "absorb": "C-PML", "cross": 0.3, "free_surface": True, "frequency": 40.0,
       "source": "Explosive", "sources": [[300.0, 4.0]],
       "receivers": [[310.0, d] for d in range(50, 751, 10)],
       "components": ["vz"], "engine": "auto"}
(folder / "job.json").write_text(json.dumps(job, indent=1))
subprocess.run([sys.executable, "-m", "vspx_fd", "job.json"], cwd=folder, check=True,
               env={**__import__("os").environ,
                    "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
vz = np.load(folder / "shot1.npz")["vz"]
print(f"record: {vz.shape[0]} receivers x {vz.shape[1]} samples, every {job['dt'] * job['every'] * 1e3:g} ms")
try:
    import matplotlib.pyplot as plt
    t = np.arange(vz.shape[1]) * job["dt"] * job["every"]
    plt.imshow(vz.T / np.abs(vz).max(axis=1), aspect="auto", cmap="gray", vmin=-1, vmax=1,
               extent=(50, 750, t[-1], 0))
    plt.xlabel("receiver depth, m"); plt.ylabel("time, s"); plt.title("vz, normalised per trace")
    plt.savefig(folder / "two_layers.png", dpi=120)
    print("picture:", folder / "two_layers.png")
except ImportError:
    pass
