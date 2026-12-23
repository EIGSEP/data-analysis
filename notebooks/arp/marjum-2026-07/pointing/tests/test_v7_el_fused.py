"""Tests for the v7 fused-elevation functions on synthetic arrays. Run with::

    python -m pytest notebooks/arp/marjum-2026-07/pointing/tests
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "fuse", os.path.join(HERE, "fuse.py"))
fuse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fuse)


def _rx(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_fused_gravity_is_the_third_row():
    rng = np.random.default_rng(1)
    ypr = rng.uniform([-180, -89, -180], [180, 89, 180], (50, 3))
    rows = np.array([(_rz(-y) @ _rx(p) @ _ry(r))[2] for y, p, r in ypr])
    np.testing.assert_allclose(fuse.fused_gravity(ypr[:, 1], ypr[:, 2]),
                               rows, atol=1e-15)


def test_el_fused_recovers_el():
    el = np.linspace(-179, 179, 359)
    up = np.column_stack([np.zeros_like(el), np.sin(np.radians(el)),
                          np.cos(np.radians(el))])
    pitch = np.degrees(np.arcsin(up[:, 1]))
    roll = np.degrees(np.arctan2(-up[:, 0], up[:, 2]))
    np.testing.assert_allclose(fuse.el_fused(pitch, roll, np.eye(3)), el,
                               atol=1e-12)


def _roll_series(n=400, seed=2):
    rng = np.random.default_rng(seed)
    return -177.0 + 0.5 * rng.standard_normal(n)


def test_wrap_straddle_flags_linear_means_across_180():
    x = _roll_series()
    bad = [50, 51, 200, 333]
    x[[50, 51]] = (179.5 - 179.5) / 2               # two records: ~0
    x[200] = (179.0 + 179.0 - 179.0) / 3            # three: ~+60
    x[333] = (-179.0 - 179.0 + 179.0) / 3           # ~-60
    out = fuse.wrap_straddle(x, np.ones(x.size, bool))
    assert np.flatnonzero(out).tolist() == bad


def test_wrap_straddle_ignores_real_crossings_and_other_angles():
    valid = np.ones(400, bool)
    # a smooth pass through +-180 deg
    assert not fuse.wrap_straddle(fuse.wrap180(170 + 0.05 * np.arange(400)),
                                  valid).any()
    # a 100 deg glitch far from +-180 deg
    x = 2.0 + 0.5 * np.random.default_rng(3).standard_normal(400)
    x[100] = 102.0
    assert not fuse.wrap_straddle(x, valid).any()
    # rows not valid are never flagged and do not enter the medians
    x = _roll_series()
    x[50] = 0.0
    valid[50] = False
    assert not fuse.wrap_straddle(x, valid).any()


def _straddled_series(seed, n=600):
    """Means of 2 or 3 records of a roll swaying about +-180 deg.

    Returns (t, linear means, circular means): the recorder's and the truth.
    """
    rng = np.random.default_rng(seed)
    t = 0.537 * np.arange(n)
    lin, circ = np.empty(n), np.empty(n)
    for i in range(n):
        k = rng.integers(2, 4)
        ts = t[i] + 0.2 * np.arange(k)
        x = 179.6 + 0.8 * np.sin(2 * np.pi * ts / 11.1) \
            + 0.3 * rng.standard_normal(k)
        lin[i], circ[i] = fuse.wrap180(x).mean(), fuse.wrap180(x.mean())
    return t, lin, circ


@pytest.mark.parametrize("records", [
    (179, -178), (-179.5, 178), (178, 179, -177), (179, -178, -176),
    (-179.9, 179.9, 179.8)])
def test_reconstruct_gives_the_exact_circular_mean(records):
    x = np.full(41, 179.0)
    x[20] = np.mean(records)
    circ = 180.0 + np.mean(fuse.wrap180(np.array(records) - 180.0))
    t, valid = 0.537 * np.arange(41), np.ones(41, bool)
    bad = fuse.wrap_straddle(x, valid)
    assert np.flatnonzero(bad).tolist() == [20]
    out, done = fuse.reconstruct_straddle(x, t, valid, bad)
    assert np.array_equal(done, bad)
    assert abs(fuse.wrap180(out[20] - circ)) < 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_reconstruct_swaying_series(seed):
    t, lin, circ = _straddled_series(seed)
    valid = np.ones(t.size, bool)
    bad = np.abs(fuse.wrap180(lin - circ)) > 1.0
    assert {-60, 0, 60} == set(np.round(lin[bad] / 60).astype(int) * 60)
    out, done = fuse.reconstruct_straddle(lin, t, valid, bad)
    assert not np.any(done & ~bad) and done.sum() > 0.8 * bad.sum()
    assert np.abs(fuse.wrap180(out - circ))[done].max() < 1e-12
    # every other row, unresolved straddles included, is as recorded
    assert out[~done].tobytes() == lin[~done].tobytes()
    # the neighbours' interpolation, blind to the rows' values, agrees
    d = fuse.wrap180(fuse.interpolate_straddle(lin, t, valid, bad) - out)
    assert np.array_equal(np.isfinite(d), done) and np.nanmax(np.abs(d)) < 2


def test_reconstruct_is_continuous_through_a_smooth_crossing():
    t = 0.537 * np.arange(200)
    true = 175.0 + 0.05 * np.arange(200)            # crosses at row 100
    x = fuse.wrap180(true)
    x[99:102] += [-120.0, 180.0, 120.0]             # 1 of 3, 1 of 2, 2 of 3
    valid = np.ones(t.size, bool)
    bad = fuse.wrap_straddle(x, valid)
    assert np.flatnonzero(bad).tolist() == [99, 100, 101]
    for out in (fuse.reconstruct_straddle(x, t, valid, bad)[0],
                np.where(bad, fuse.interpolate_straddle(x, t, valid, bad), x)):
        np.testing.assert_allclose(fuse.wrap180(np.diff(out)), 0.05,
                                   atol=1e-9)
        assert np.all((out >= -180) & (out < 180))


def test_reconstruct_leaves_unclear_straddles():
    t = 0.537 * np.arange(200)
    x = np.full(200, -178.0)
    bad = np.zeros(200, bool)
    bad[[0, 50, 100, 150, 199]] = True
    x[bad] = 0.0                                    # 0, 199: one neighbour
    x[50] = 36.0                                    # the split is not clear
    x[[99, 101]] = -100.0                           # no neighbour near +-180
    t[151:] += 60.0                                 # a gap in the record
    out, done = fuse.reconstruct_straddle(x, t, np.ones(200, bool), bad)
    assert not done.any()
    np.testing.assert_array_equal(out, x)


def _sweeps(k=-0.04, seed=4, n=6000):
    """el sweeping +-170 deg sinusoidally, d = c + k rate + L(el) + noise."""
    rng = np.random.default_rng(seed)
    t = 1.8e9 + 0.537 * np.arange(n)
    el = 170.0 * np.sin(2 * np.pi * (t - t[0]) / 120.0)
    rate = fuse.el_rate(el, t)
    noise = 0.2 * rng.standard_normal(n)
    d = 0.3 + k * rate + 0.3 * np.cos(np.radians(2 * el)) + noise
    return t, el, rate, noise, d


def test_el_offset_recovers_lag_and_remainder():
    k = -0.04
    t, el, rate, noise, d = _sweeps(k)
    off, info = fuse.el_offset(el + d, el, t)
    assert abs(info["k_s"] - k) < 3 * info["k_sigma_s"]
    assert 0 < info["k_sigma_formal_s"] and 0 < info["k_sigma_s"]
    assert info["c_deg"] == pytest.approx(np.mean(d), abs=1e-12)  # the mean
    # the offset keeps the lag and the noise, not the el-locked profile or c
    resid = off - (k * rate + noise)
    assert np.sqrt(np.mean(resid ** 2)) < 0.05
    assert info["n_rows"] == t.size


def test_el_offset_use_and_missing_rows():
    t, el, _, _, d = _sweeps()
    use = np.ones(t.size, bool)
    use[100:120] = False
    elf = el + d
    elf[500] = np.nan
    off, info = fuse.el_offset(elf, el, t, use=use)
    assert np.isnan(off[100:120]).all() and np.isnan(off[500])
    assert np.isfinite(np.delete(off, list(range(100, 120)) + [500])).all()
    assert info["n_rows"] == t.size - 21
    # an unused row with a wild value does not move the fit
    elf2 = elf.copy()
    elf2[110] += 90.0
    off2, info2 = fuse.el_offset(elf2, el, t, use=use)
    assert info2["k_s"] == pytest.approx(info["k_s"], abs=1e-15)
    np.testing.assert_array_equal(off2, off)


def test_el_locked_profile_per_direction():
    el = np.array([-178.0, -177.0, 2.0, 3.0, 2.5, 90.0])
    x = np.array([1.0, 3.0, 10.0, 20.0, np.nan, 5.0])
    direction = np.array([1, 1, 1, -1, -1, -1])
    out, prof = fuse.el_locked(x, el, direction)
    np.testing.assert_allclose(out, [2.0, 2.0, 10.0, 20.0, 20.0, 5.0])
    assert prof[1].size == prof[-1].size == 72
    assert prof[1][36] == 10.0 and prof[-1][36] == 20.0
    assert prof[1][54] == 0.0          # no data: 0
