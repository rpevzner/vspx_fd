# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The CUDA programs, compiled for the processor: every thread of the grid is run in a loop. Checks that
the text an NVIDIA card would run gives the same numbers as numpy, without a card."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest
from cases import CASES, FIELD, grid

from vspx_fd import cuda, kernel, scheme, stencil

PRELUDE = """
#include <math.h>
struct U3 { unsigned x, y, z; };
static U3 blockIdx, blockDim = {1, 1, 1}, threadIdx = {0, 0, 0};
#define __global__
#define __restrict__
"""


def driver(name: str, count: int) -> str:
    args = ", ".join(f"a[{k}]" for k in range(count))
    return (f'extern "C" void run_{name}(float** a) {{ for (unsigned y = 0; y < R; y++) for (unsigned x = 0; '
            f'x < C; x++) {{ blockIdx.x = x; blockIdx.y = y; {name}({args}); }} }}\n')


class Emulated:
    """cuda.Fields with numpy arrays and the programs compiled for the processor."""

    def __init__(self, g, source, field, folder):
        p = stencil.programs(g, source, field)
        self.p, self.g = p, g
        text = PRELUDE + cuda.source(p) + driver("fd_velocity", len(p.inputs_v) + len(p.out_v)) \
            + driver("fd_stress", len(p.inputs_s) + len(p.out_s))
        (folder / "fd.cpp").write_text(text)
        subprocess.run(["c++", "-O1", "-shared", "-fPIC", "-o", str(folder / "fd.so"), str(folder / "fd.cpp")],
                       check=True, capture_output=True)
        self.lib = ctypes.CDLL(str(folder / "fd.so"))
        f32 = lambda a: np.ascontiguousarray(a, np.float32)
        self.a = {k: f32(getattr(g, k)) for k in ("bx", "bz", "c11", "c13", "c33", "c55")}
        if g.px is not None:
            self.a.update(px=f32(g.px), pz=f32(g.pz))
        if g.taper is not None:
            self.a["taper"] = f32(g.taper)
        for k in ("vx", "vz", "txx", "tzz", "txz", *p.memory_v, *p.memory_s):
            self.a[k] = np.zeros(g.shape, np.float32)
            self.a[k + "_new"] = np.zeros(g.shape, np.float32)

    def _run(self, name, inputs, outputs):
        arrays = [self.a[k] for k in (*inputs, *outputs)]
        pointers = (ctypes.POINTER(ctypes.c_float) * len(arrays))(
            *[a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in arrays])
        getattr(self.lib, f"run_{name}")(pointers)
        for k in outputs:
            self.a[k[:-4]], self.a[k] = self.a[k], self.a[k[:-4]]

    def step(self, value):
        self.a["src"] = np.array([value], np.float32)
        self._run("fd_velocity", self.p.inputs_v, self.p.out_v)
        self._run("fd_stress", self.p.inputs_s, self.p.out_s)


@pytest.mark.skipif(not shutil.which("c++"), reason="no C++ compiler")
@pytest.mark.parametrize("name", CASES)
def test_cuda_programs_give_the_numbers_of_numpy(tmp_path, name):
    g, kind, h, dt, f0 = grid(**CASES[name])
    source, field = (40 + g.top, 60), FIELD[kind]
    wavelet = -np.gradient(scheme.ricker(400, dt, f0)) / h ** 2
    a = kernel.Fields(g, np, "numpy")
    b = Emulated(g, source, field, tmp_path)
    top = dict.fromkeys(("vx", "vz", "txx", "tzz", "txz"), 0.0)  # the largest of all times: the waves leave the grid
    for value in wavelet:
        a.step((field, *source, float(value)))
        b.step(float(value))
        top = {k: max(v, float(np.abs(getattr(a, k)[g.top:]).max())) for k, v in top.items()}
    for k in ("vx", "vz", "txx", "tzz", "txz"):  # above the free surface only numpy writes the image
        x, y = getattr(a, k)[g.top:], b.a[k][g.top:]
        if name == "fluid" and k == "txz":
            assert not x.any() and not y.any()
            continue
        assert top[k] > 0 and np.abs(x - y).max() <= 3e-5 * top[k], (name, k)
    assert "__global__ void fd_velocity" in cuda.source(b.p) and "expf" in cuda.source(b.p)
