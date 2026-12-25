# vspx_fd

Elastic waves in a vertical plane by finite differences: the open computing engine of SeisX.

**Programs that run without Python** (the engine and the studio, for macOS, Ubuntu and Windows) are in [Releases](https://github.com/rpevzner/vspx_fd/releases/latest): see [Built programs](#built-programs).

- Velocity-stress scheme on a staggered grid (Virieux, 1986), operators of any even order (Levander, 1988).
- Isotropic media, fluids, and media with a vertical axis of symmetry (Thomsen's epsilon and delta).
- Free surface by images of the stresses. Absorbing frames: C-PML (Komatitsch and Martin, 2007),
  M-PML (Meza-Fajardo and Papageorgiou, 2008), damping (Cerjan et al., 1985).
- Records velocities, pressure and strain rates (what a fibre measures).
- Runs on Apple graphics through MLX and on NVIDIA graphics through CuPy: one pass over the grid per update.
  Both programs are generated from one text (stencil.py); tests compile the CUDA text for the processor
  and compare it with numpy. Falls back to numpy.

For years our modelling ran on SOFI2D (Bohlen and co-authors), and this engine does the same job.
It was written from the publications above; no code of other programs is used. We learned from open
work, so we give this back.

## Use

    python -m vspx_fd job.json        # or bin/vspx_fd job.json; the job file is described in vspx_fd/__main__.py
    python examples/two_layers.py     # zero-offset VSP over two layers, a picture if matplotlib is there
    python -m pytest tests

Needs Python 3.10+ and numpy; MLX for Apple graphics, CuPy for NVIDIA graphics.

## Built programs

[Releases](https://github.com/rpevzner/vspx_fd/releases) carry programs that run without Python, for macOS
(Apple processors), Ubuntu and Windows:

- `vspx_fd-engine-…`: this engine. Unpack, run `vspx_fd --check`, then `vspx_fd job.json`. The source of
  a build is this repository at the tag of its release; it is built by `packaging/build.py --engine`.
- `vspx_fd-studio-…`: a window to draw a model, place sources and receivers and look at the records, with
  this engine in it. The window is free to use under its EULA (in the package); the engine in it stays
  under the GPL.

On macOS the programs are not yet signed with a developer name: the first time, open them from Finder
with right click → Open.

## Checked against exact answers

`tests/test_exact.py` compares the engine with what is known without it: the field of a line explosion
in a fluid (the 2D Green function), the reflection coefficient of a flat boundary at normal incidence.
Run longer by hand on 24 December 2026, on numpy:

| What | Exact | Engine |
|---|---|---|
| Pulse in a fluid at 100–400 m, correlation with the exact one | 1 | 0.996 |
| Amplitude at 400 m / at 100 m | 0.4992 | 0.4986 |
| Reflection coefficient, impedances 2·10⁶ and 6·10⁶ | 0.500 | 0.497 |
| Rayleigh wave / Vs, Poisson solid, free surface | 0.9194 | 0.9216 |
| VTI P wave along the layers (Vp 3000, epsilon 0.2), m/s | 3549.6 | 3549.2 |
| What comes back from the frame, C-PML / M-PML / damping | — | −92 / −92 / −44 dB |
| Apple graphics against numpy, largest difference / peak | 0 | 3·10⁻⁶ |

The job says what the wavelet is (`signature`): the moment of an explosion (N·m/m) or its rate
(N·m/(m·s), integrated), or the force (N/m). A positive moment is an expansion (Aki and Richards), so far
from the source the pressure is the second derivative of the moment: a Ricker of 25 Hz gives a record
with its peak at about 33 Hz. Keep this in mind when choosing the frequency and the cell. SOFI2D adds its
signal to the normal stresses as it is given: a moment M is a SOFI2D signal of −M. Velocities are in m/s;
pressure is the mean stress of plane strain, in Pa, as in SOFI2D: in a fluid the pressure itself.
Against SPECFEM2D (an explosion in an elastic space, 300 m away) the velocities agree within 1.5 %.

Changes in 0.1.1: the explosion had the sign of SOFI2D, opposite to a moment (Aki and Richards); pressure
was twice the pressure in a fluid. Both are corrected, and the job takes `signature`.

## Licence

GNU General Public License, version 3 or later: see LICENSE.

## References

- Aki, K., Richards, P. G., 2002. Quantitative Seismology, 2nd edition. University Science Books.
- Cerjan, C., Kosloff, D., Kosloff, R., Reshef, M., 1985. A nonreflecting boundary condition for discrete acoustic and elastic wave equations. Geophysics 50, 705–708.
- Komatitsch, D., Martin, R., 2007. An unsplit convolutional perfectly matched layer improved at grazing incidence for the seismic wave equation. Geophysics 72, SM155–SM167.
- Levander, A. R., 1988. Fourth-order finite-difference P-SV seismograms. Geophysics 53, 1425–1436.
- Meza-Fajardo, K. C., Papageorgiou, A. S., 2008. A nonconvolutional, split-field, perfectly matched layer for wave propagation in isotropic and anisotropic elastic media. Bulletin of the Seismological Society of America 98, 1811–1836.
- Thomsen, L., 1986. Weak elastic anisotropy. Geophysics 51, 1954–1966.
- Virieux, J., 1986. P-SV wave propagation in heterogeneous media: velocity-stress finite-difference method. Geophysics 51, 889–901.
