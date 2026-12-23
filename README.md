# vspx_fd

Elastic waves in a vertical plane by finite differences: the open computing engine of SeisX.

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

## Licence

GNU General Public License, version 3 or later: see LICENSE.

## References

- Cerjan, C., Kosloff, D., Kosloff, R., Reshef, M., 1985. A nonreflecting boundary condition for discrete acoustic and elastic wave equations. Geophysics 50, 705–708.
- Komatitsch, D., Martin, R., 2007. An unsplit convolutional perfectly matched layer improved at grazing incidence for the seismic wave equation. Geophysics 72, SM155–SM167.
- Levander, A. R., 1988. Fourth-order finite-difference P-SV seismograms. Geophysics 53, 1425–1436.
- Meza-Fajardo, K. C., Papageorgiou, A. S., 2008. A nonconvolutional, split-field, perfectly matched layer for wave propagation in isotropic and anisotropic elastic media. Bulletin of the Seismological Society of America 98, 1811–1836.
- Thomsen, L., 1986. Weak elastic anisotropy. Geophysics 51, 1954–1966.
- Virieux, J., 1986. P-SV wave propagation in heterogeneous media: velocity-stress finite-difference method. Geophysics 51, 889–901.
