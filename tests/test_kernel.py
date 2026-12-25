# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
import numpy as np
import pytest

from vspx_fd import kernel, scheme


def test_weights():
    assert np.allclose(scheme.taylor(2), [9 / 8, -1 / 24])
    assert np.allclose(scheme.taylor(4), [1225 / 1024, -245 / 3072, 49 / 5120, -5 / 7168])


def shot(engine="numpy", absorb="C-PML", free=False, steps=600, n=160, vs=1150.0, **more):
    h, dt, f0 = 2.5, 4e-4, 40.0
    vp, vs, rho = (np.full((n, n), v) for v in (2000.0, vs, 2000.0))
    g = scheme.prepare(vp, vs, rho, h, dt, absorb=absorb, free=free, frequency=f0, **more)
    rec = np.array([[n // 2 + 30, n // 2], [n // 2, n // 2 + 30], [n // 2 + 20, n // 2 + 20]])
    return kernel.simulate(g, h, dt, scheme.ricker(steps, dt, f0), (n // 2, n // 2), rec,
                           components=("vz", "vx", "p", "ezz"), engine=engine), dt, h


def test_direct_wave_time_and_symmetry():
    out, dt, h = shot()
    t = np.abs(out["p"][0]).argmax() * dt
    assert abs(t - (1.5 / 40 + 30 * h / 2000)) < 4e-3  # in a plane the peak comes a little early
    # an explosion: the same wave down and to the right, no shear
    assert np.allclose(out["vz"][0], out["vx"][1], atol=2e-3 * np.abs(out["vz"][0]).max())
    assert np.abs(out["vx"][0]).max() < 1e-3 * np.abs(out["vz"][0]).max()
    assert np.allclose(out["p"][0], out["p"][1], atol=1e-4 * np.abs(out["p"]).max())


def test_frames_absorb():
    for absorb in ("C-PML", "M-PML", "Damping"):
        out, *_ = shot(absorb=absorb, steps=1500, frame=40 if absorb == "Damping" else 20, cross=0.3)
        p = np.abs(out["p"][0])
        assert p[700:].max() < (0.02 if absorb == "Damping" else 0.005) * p.max(), absorb


def test_free_surface_reflects():
    out, dt, h = shot(free=True, steps=900, n=160)
    p = out["p"][0]  # 110 rows deep under a source 80 rows deep: direct wave, then the ghost of opposite sign
    direct, ghost = (np.abs(p).argmax() * dt + extra * h / 2000 for extra in (0, 160))
    a, b = (p[int(round(t / dt))] for t in (direct, ghost))
    assert a < 0 < b and 0.2 < -b / a < 0.6  # a moment as a Ricker: the second derivative peaks below zero;
    # cylindrical spreading: sqrt(30 / 190) = 0.4


def test_graphics_card_gives_the_same():
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return
    for more in (dict(free=True), dict(absorb="M-PML", cross=0.5), dict(absorb="Damping", frame=30)):
        a, *_ = shot(steps=1200, **more)
        b, *_ = shot("mlx", steps=1200, **more)
        for k in a:
            assert np.allclose(a[k], b[k], atol=3e-5 * np.abs(a[k]).max()), (more, k)


def test_vertical_axis_of_symmetry():
    """With epsilon the wave is faster along the layers by sqrt(1 + 2 epsilon), the same across them."""
    n, h, dt, f0 = 200, 2.5, 3e-4, 40.0
    vp, vs, rho = (np.full((n, n), v) for v in (2000.0, 1000.0, 2000.0))
    rec = np.array([[n // 2 + 60, n // 2], [n // 2, n // 2 + 60]])
    peak = {}
    for name, eps in (("iso", 0.0), ("vti", 0.2)):
        g = scheme.prepare(vp, vs, rho, h, dt, free=False, frequency=f0, epsilon=np.full((n, n), eps),
                           delta=np.full((n, n), eps / 2))
        out = kernel.simulate(g, h, dt, scheme.ricker(700, dt, f0), (n // 2, n // 2), rec, components=("p",))
        peak[name] = np.abs(out["p"]).argmax(axis=1) * dt - 1.5 / f0
    assert abs(peak["vti"][0] - peak["iso"][0]) < 1e-3
    assert abs(peak["iso"][1] / peak["vti"][1] - np.sqrt(1.4)) < 0.03


def test_the_engine_checks_itself():
    from vspx_fd import __main__ as engine
    assert engine.main(["--version"]) == 0 and engine.main(["--check"]) == 0


def test_what_the_wavelet_is():
    from vspx_fd import scheme
    w, dt = scheme.ricker(400, 1e-3, 25.0), 1e-3
    assert scheme.signature(w, dt, "Explosive") is not None
    np.testing.assert_allclose(scheme.signature(w, dt, "Explosive", "Moment rate"), np.cumsum(w) * dt)
    np.testing.assert_array_equal(scheme.signature(w, dt, "Vertical force"), w)
    with pytest.raises(ValueError, match="takes a wavelet of Force"):
        scheme.signature(w, dt, "Vertical force", "Moment")
