# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The engine against answers known without it."""
import numpy as np
import pytest

from vspx_fd import kernel, scheme


def green2d(s, dt, r, c):
    """A line source in 2D: s convolved with H(t - r/c) / sqrt(t^2 - r^2/c^2)."""
    t = (np.arange(len(s)) + 0.5) * dt
    g = np.where(t > r / c, 1 / np.sqrt(np.maximum(t ** 2 - (r / c) ** 2, 1e-30)), 0.0)
    return np.convolve(s, g)[:len(s)] * dt


def fluid(vp, rho, h, dt, steps, f, source, receivers):
    g = scheme.prepare(vp, np.zeros_like(vp), rho, h, dt, order=4, frame=30, free=False, frequency=f)
    w = scheme.ricker(steps, dt, f)
    p = kernel.simulate(g, h, dt, w, source, np.asarray(receivers), components=["p"], engine="numpy")["p"]
    return w, p


def test_a_line_explosion_in_a_fluid_is_the_second_derivative_of_its_moment():
    """A positive moment is an expansion (Aki and Richards); the pressure is in Pa."""
    c, h, dt, f = 2000.0, 2.0, 0.0004, 25.0
    vp, rho = np.full((260, 260), c), np.full((260, 260), 1000.0)
    w, p = fluid(vp, rho, h, dt, 700, f, (130, 130), [(130, 160), (130, 220)])
    # a positive moment is an expansion (Aki and Richards): p = M'' * G / (2 pi c^2), G the line source above
    moment = np.gradient(np.gradient(w, dt), dt)
    exact = [green2d(moment, dt, d * h, c) / (2 * np.pi * c ** 2) for d in (30, 90)]
    for trace, e in zip(p, exact):
        assert np.dot(trace, e) / np.linalg.norm(trace) / np.linalg.norm(e) > 0.995
    ratio, want = np.abs(p[1]).max() / np.abs(p[0]).max(), np.abs(exact[1]).max() / np.abs(exact[0]).max()
    assert abs(ratio / want - 1) < 0.01
    # the pressure itself, in Pa, against the exact answer in frequency (Hankel function): 0.5 %
    hankel2 = pytest.importorskip("scipy.special").hankel2
    n = 8 * len(w)
    m, omega = np.fft.rfft(w, n), 2 * np.pi * np.fft.rfftfreq(n, dt)
    for trace, d in zip(p, (30, 90)):
        g = np.zeros_like(m)
        g[1:] = -0.25j * hankel2(0, omega[1:] * d * h / c)  # outgoing for exp(+i omega t)
        e = np.fft.irfft(-omega ** 2 * m * g / c ** 2, n)[:len(w)]
        assert abs(np.dot(trace, e) / np.dot(e, e) - 1) < 0.005


def test_reflection_coefficient_at_normal_incidence():
    h, dt, f = 2.0, 0.0004, 25.0
    vp, rho = np.full((520, 260), 2000.0), np.full((520, 260), 1000.0)
    vp[330:], rho[330:] = 3000.0, 2000.0
    _, p = fluid(vp, rho, h, dt, 1500, f, (60, 130), [(160, 130)])
    t = np.arange(p.shape[1]) * dt
    d1, d2 = 100 * h, (330 - 60 + 330 - 160) * h - h  # direct and reflected paths
    near = lambda path: (t > path / 2000 + 0.02) & (t < path / 2000 + 0.14)
    a, b = p[0][near(d1)], p[0][near(d2)]
    peak = lambda x: x[np.argmax(np.abs(x))]
    r = peak(b) / peak(a) * np.sqrt(d2 / d1)  # far field: 1 / sqrt(distance)
    assert abs(r - 0.5) < 0.01
