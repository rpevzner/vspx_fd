# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The CUDA programs, compiled by the compiler of NVIDIA itself (NVRTC). It needs no card, only its library:
pip install nvidia-cuda-nvrtc-cu12 (Linux, Windows). VSPX_NEED=compiler or card: without it a failure, not a skip."""
import ctypes
import os
from importlib import metadata

import pytest
from cases import CASES, FIELD, grid

from vspx_fd import cuda, stencil


def library():
    try:
        for f in metadata.files("nvidia-cuda-nvrtc-cu12") or []:
            if f.name.startswith("libnvrtc.so"):
                return ctypes.CDLL(str(f.locate()))
    except (metadata.PackageNotFoundError, OSError):
        pass
    return None


NVRTC = library()


def compiled(text: str, *options: str) -> tuple[int, str]:
    """Code of the compiler and what it says."""
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    assert NVRTC.nvrtcCreateProgram(ctypes.byref(program), text.encode(), b"fd.cu", 0, None, None) == 0
    try:
        given = (ctypes.c_char_p * len(options))(*[o.encode() for o in options])
        code = NVRTC.nvrtcCompileProgram(program, len(options), given)
        NVRTC.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        said = ctypes.create_string_buffer(size.value + 1)
        NVRTC.nvrtcGetProgramLog(program, said)
        return code, said.value.decode()
    finally:
        NVRTC.nvrtcDestroyProgram(ctypes.byref(program))


def test_the_compiler_is_here_when_it_is_needed():
    if NVRTC is None and os.environ.get("VSPX_NEED") in ("compiler", "card"):
        pytest.fail("NVRTC is not installed")


@pytest.mark.skipif(NVRTC is None, reason="no compiler of NVIDIA")
@pytest.mark.parametrize("name", CASES)
def test_nvidia_compiles_the_programs(name):
    g, source, *_ = grid(**CASES[name])
    text = cuda.source(stencil.programs(g, (40 + g.top, 60), FIELD[source]))
    for card in ("sm_75", "sm_86"):  # T4 of g4dn, A10G of g5: down to the code of the card
        code, said = compiled(text, f"--gpu-architecture={card}", "--use_fast_math")
        assert code == 0 and "warning" not in said, said


@pytest.mark.skipif(NVRTC is None, reason="no compiler of NVIDIA")
def test_a_wrong_program_is_refused():
    code, said = compiled('extern "C" __global__ void f(float* a) { a[0] = nothing; }', "--gpu-architecture=sm_75")
    assert code != 0 and "nothing" in said
