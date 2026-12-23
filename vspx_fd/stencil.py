# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The time step written once, as text: two programs over the grid, one for the velocities and one for the
stresses. A dialect (metal.py, cuda.py) gives the thread's place in the grid, exp and the frame of a
program; the bodies are the same, so all graphics cards compute the same numbers.

The free surface is imaged when a stress is read, so the rows above it need not be rewritten.
"""
from __future__ import annotations

from dataclasses import dataclass

from .scheme import Grid

HEADER = """
#define WR(r) (((r) + R) % R)
#define WC(c) (((c) + C) % C)
#define AT(f, r, c) f[WR(r) * C + WC(c)]
#define TZZ(r, c) ((FREE && WR(r) < TOP) ? -tzz[(2 * TOP - WR(r)) * C + WC(c)] : AT(tzz, r, c))
#define TXZ(r, c) ((FREE && WR(r) < TOP) ? -txz[(2 * TOP - 1 - WR(r)) * C + WC(c)] : AT(txz, r, c))
#define LAYER(value, was, now, damp, alpha) { float d_ = damp; \\
    if (d_ > 0.0f) { float b_ = EXP(-(d_ + alpha) * DT); \\
        float m_ = b_ * was[o] + d_ / (d_ + alpha) * (b_ - 1.0f) * value; now[o] = m_; value += m_; } \\
    else now[o] = 0.0f; }
"""
HEAD = """
    int j = COL, i = ROW;
    if (i >= R || j >= C) return;
    int o = i * C + j;
"""


@dataclass
class Programs:
    consts: str  # #define lines of the sizes and numbers of this grid
    velocity: str  # body of the program for the velocities
    stress: str
    inputs_v: list  # names of the arrays it reads, in order
    out_v: list  # names of the arrays it writes: "<field>_new"
    inputs_s: list
    out_s: list
    memory_v: list  # memory variables of the absorbing layer, updated with the velocities
    memory_s: list


def programs(g: Grid, source: tuple, field: str) -> Programs:
    """source: (row, column) on the padded grid; field: where the source goes, 'vx', 'vz' or 't'."""
    rows, columns = g.shape
    layers, taper = g.px is not None, g.taper is not None
    consts = "".join(f"#define {k} {v}\n" for k, v in (
        ("R", rows), ("C", columns), ("TOP", g.top), ("FREE", int(g.free)), ("SR", source[0]),
        ("SC", source[1]), ("DT", f"{g.dt:.9e}f"), ("SHARE", f"{g.share:.9e}f")))
    w = [f"{float(c):.9e}f" for c in g.weights]
    total = lambda name, terms: f"    float {name} = " + " + ".join(
        f"{w[k - 1]} * ({a} - {b})" for k, (a, b) in enumerate(terms, 1)) + ";\n"
    ks = range(1, g.n + 1)
    layer = (lambda value, name, damp, alpha: f"    LAYER({value}, {name}, {name}_new, {damp}, {alpha})\n") \
        if layers else (lambda *a: "")
    dx = lambda half: f"(px[{half} * C + j] + SHARE * pz[i])"
    dz = lambda half: f"(pz[{half} * R + i] + SHARE * px[j])"
    ax, az = (lambda half: f"px[{2 + half} * C + j]"), (lambda half: f"pz[{2 + half} * R + i]")
    fade = " * taper[o]" if taper else ""
    push = lambda name: " + ((i == SR && j == SC) ? src[0] : 0.0f)" if field == name else ""
    velocity = HEAD + (
        total("a", [(f"AT(txx, i, j + {k})", f"AT(txx, i, j - {k - 1})") for k in ks])
        + layer("a", "m_txx_x", dx(1), ax(1))
        + total("b", [(f"TXZ(i + {k - 1}, j)", f"TXZ(i - {k}, j)") for k in ks])
        + layer("b", "m_txz_z", dz(0), az(0))
        + total("c", [(f"TXZ(i, j + {k - 1})", f"TXZ(i, j - {k})") for k in ks])
        + layer("c", "m_txz_x", dx(0), ax(0))
        + total("d", [(f"TZZ(i + {k}, j)", f"TZZ(i - {k - 1}, j)") for k in ks])
        + layer("d", "m_tzz_z", dz(1), az(1))
        + f"    vx_new[o] = (vx[o] + bx[o] * (a + b){push('vx')}){fade};\n"
        + f"    vz_new[o] = (vz[o] + bz[o] * (c + d){push('vz')}){fade};\n")
    blast = " - ((i == SR && j == SC) ? src[0] : 0.0f)" if field == "t" else ""
    stress = HEAD + (
        total("ex", [(f"AT(vx, i, j + {k - 1})", f"AT(vx, i, j - {k})") for k in ks])
        + layer("ex", "m_vx_x", dx(0), ax(0))
        + total("ez", [(f"AT(vz, i + {k - 1}, j)", f"AT(vz, i - {k}, j)") for k in ks])
        + layer("ez", "m_vz_z", dz(0), az(0))
        + total("a", [(f"AT(vx, i + {k}, j)", f"AT(vx, i - {k - 1}, j)") for k in ks])
        + layer("a", "m_vx_z", dz(1), az(1))
        + total("b", [(f"AT(vz, i, j + {k})", f"AT(vz, i, j - {k - 1})") for k in ks])
        + layer("b", "m_vz_x", dx(1), ax(1))
        + f"    txx_new[o] = (txx[o] + c11[o] * ex + c13[o] * ez{blast}){fade};\n"
        + f"    tzz_new[o] = (tzz[o] + c13[o] * ex + c33[o] * ez{blast}){fade};\n"
        + f"    txz_new[o] = (txz[o] + c55[o] * (a + b)){fade};\n")
    extra = (["px", "pz"] if layers else []) + (["taper"] if taper else []) + ["src"]
    mv = ["m_txx_x", "m_txz_z", "m_txz_x", "m_tzz_z"] if layers else []
    ms = ["m_vx_x", "m_vz_z", "m_vx_z", "m_vz_x"] if layers else []
    return Programs(consts, velocity, stress,
                    ["vx", "vz", "txx", "tzz", "txz", "bx", "bz", *mv, *extra],
                    ["vx_new", "vz_new", *(m + "_new" for m in mv)],
                    ["vx", "vz", "txx", "tzz", "txz", "c11", "c13", "c33", "c55", *ms, *extra],
                    ["txx_new", "tzz_new", "txz_new", *(m + "_new" for m in ms)], mv, ms)
