# vspx_fd. Copyright (C) 2026 Roman Pevzner. GNU GPL v3 or later: see LICENSE.
"""The engine on a real NVIDIA card, against numpy. Without a card the tests are skipped; with VSPX_NEED=card
they fail, so that a run meant for the card cannot pass without it."""
import json
import os
import time

import numpy as np
import pytest
from cases import CASES, grid

from vspx_fd import __main__ as program
from vspx_fd import kernel, scheme

ALL = ("vz", "vx", "p", "ezz", "exx")


@pytest.fixture(autouse=True)
def card():
    try:
        return kernel.backend("cuda")[1]
    except ValueError as e:
        if os.environ.get("VSPX_NEED") == "card":
            pytest.fail(str(e))
        pytest.skip(str(e))


def shot(engine, g, source, h, dt, f0, steps=600, **more):
    receivers = np.array([[90, 60], [60, 85], [30, 35], [75, 80]])
    return kernel.simulate(g, h, dt, scheme.ricker(steps, dt, f0), (45, 60), receivers, kind=source,
                           components=ALL, engine=engine, rho_source=2000.0, **more)


def close(a: dict, b: dict, share: float = 1e-4) -> None:
    for k in a:
        top = np.abs(a[k]).max()
        assert np.isfinite(b[k]).all() and a[k].shape == b[k].shape, k
        assert top > 0 and np.abs(a[k] - b[k]).max() <= share * top, (k, np.abs(a[k] - b[k]).max() / top)


@pytest.mark.parametrize("name", CASES)
def test_the_card_gives_the_numbers_of_numpy(name):
    args = grid(**CASES[name])
    close(shot("numpy", *args), shot("cuda", *args))


def test_every_nth_step_and_a_second_shot():
    args = grid(free=True)
    first = shot("cuda", *args)
    again = shot("cuda", *args, every=4)  # nothing is left of the first shot
    for k in ALL:
        np.testing.assert_allclose(again[k], first[k][:, 3::4], atol=1e-6 * np.abs(first[k]).max())


def test_automatic_takes_the_card():
    assert kernel.backend("auto")[0] == "cuda"


def test_the_program_from_a_file(tmp_path, capsys):
    n, h = 120, 2.5
    np.savez(tmp_path / "model.npz", **{k: np.full((n, n), v, np.float32)
                                      for k, v in (("vp", 2000), ("vs", 1150), ("rho", 2000))})
    job = {"model": "model.npz", "dx": h, "dt": 3e-4, "steps": 400, "every": 2, "order": 4, "frame": 20,
           "absorb": "C-PML", "free_surface": True, "frequency": 40.0, "source": "Vertical force",
           "components": list(ALL), "sources": [[150, 50], [170, 60]], "receivers": [[150, 200], [100, 150]]}
    got = {}
    for engine in ("numpy", "cuda"):
        folder = tmp_path / engine
        folder.mkdir()
        (folder / "job.json").write_text(json.dumps({**job, "engine": engine, "model": "../model.npz"}))
        assert program.main([str(folder / "job.json")]) == 0
        assert f", {engine}: grid" in capsys.readouterr().out
        got[engine] = [dict(np.load(folder / f"shot{k}.npz")) for k in (1, 2)]
    for a, b in zip(got["numpy"], got["cuda"]):
        close(a, b)


def test_a_large_grid_stays_finite_and_is_fast(card, capsys):
    """2000 x 2000 cells: the speed is printed; the card must beat the processor, or it is not used."""
    args = grid(rows=2000, columns=2000)
    speed = {}
    for engine, steps in (("cuda", 1000), ("numpy", 10)):
        shot(engine, *args, steps=5)  # the programs are compiled here
        start = time.perf_counter()
        out = shot(engine, *args, steps=steps)
        speed[engine] = args[0].shape[0] * args[0].shape[1] * steps / (time.perf_counter() - start) / 1e6
        assert all(np.isfinite(a).all() for a in out.values())
    used = card.get_default_memory_pool().total_bytes() / 1e6
    with capsys.disabled():
        print(f"\n  million cells a second: card {speed['cuda']:.0f}, processor {speed['numpy']:.0f}; "
              f"memory of the card {used:.0f} MB")
    assert speed["cuda"] > 3 * speed["numpy"]
