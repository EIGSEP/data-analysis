"""fit_beam.py's --tilt modes, on synthetic rows. Run with::

    python -m pytest scripts/marjum-2026-07/tests
"""
import importlib.util
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope='module')
def fit_beam(tmp_path_factory):
    os.environ.setdefault('EIGSEP_CAMPAIGN_ROOT',
                          str(tmp_path_factory.mktemp('campaign')))
    spec = importlib.util.spec_from_file_location(
        'fit_beam', os.path.join(HERE, 'fit_beam.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hold_tilt(fit_beam):
    import eigsep_data.beam_mapping as bm

    model = bm.TxGeometryModel(142.164, [0, 0, 91.0], [7, 3, 0])
    raw = dict(tilt=np.array([5.5, 6.1, 0.4]))
    imu = dict(tau_deg=5.9)
    assert fit_beam.hold_tilt(model, raw, imu, 'fit') is model
    assert fit_beam.hold_tilt(model, raw, imu, 'fixed-imu').axle_tilt_deg \
        == 5.9
    held = fit_beam.hold_tilt(model, raw, imu, 'per-sample-imu')
    np.testing.assert_array_equal(held.axle_tilt_deg, raw['tilt'])
    with pytest.raises(AssertionError):
        fit_beam.hold_tilt(model, dict(tilt=np.array([5.5, np.nan])), imu,
                           'per-sample-imu')
    with pytest.raises(AssertionError):
        fit_beam.hold_tilt(model, raw, None, 'fixed-imu')


def test_solver_tolerances_default_to_unset(fit_beam):
    assert fit_beam.SOLVER_TOL == {}          # fit() then uses its defaults


def test_gtol_ftol_options_are_parsed():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, os.path.join(HERE, 'fit_beam.py'), '--help'],
        capture_output=True, text=True, check=True,
        env={**os.environ, 'EIGSEP_CAMPAIGN_ROOT': HERE}).stdout
    assert '--gtol' in out and '--ftol' in out


def test_elevation_option_is_parsed():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, os.path.join(HERE, 'fit_beam.py'), '--help'],
        capture_output=True, text=True, check=True,
        env={**os.environ, 'EIGSEP_CAMPAIGN_ROOT': HERE}).stdout
    assert '--elevation {accelerometer,corrected}' in out


def test_hold_elevation(fit_beam):
    import eigsep_data.beam_mapping as bm

    model = bm.TxGeometryModel(142.164, [0, 0, 91.0], [7, 3, 0])
    prov = {'el_fused_v7': {'el_offset': {'k_s': -0.04, 'k_sigma_s': 0.002}}}
    raw = dict(el_offset=np.array([-0.2, 0.1, 0.3]), point_prov=prov)
    held, info = fit_beam.hold_elevation(model, raw, 'accelerometer')
    assert held is model and info['mode'] == 'accelerometer'
    held, info = fit_beam.hold_elevation(model, raw, 'corrected')
    np.testing.assert_array_equal(held.el_offset_deg, raw['el_offset'])
    assert info['n_samples'] == 3 and info['table_k_s'] == -0.04
    az, el = np.array([10.0, 50.0, 200.0]), np.array([-30.0, 0.0, 60.0])
    np.testing.assert_allclose(held.rotations(az, el, np.zeros(6)),
                               model.rotations(az, el + raw['el_offset'],
                                               np.zeros(6)), atol=1e-15)
    with pytest.raises(AssertionError):
        fit_beam.hold_elevation(model, dict(raw, el_offset=None), 'corrected')
    with pytest.raises(AssertionError):
        fit_beam.hold_elevation(
            model, dict(raw, el_offset=np.array([0.1, np.nan, 0.2])),
            'corrected')


def test_subtract_clock_spurs(fit_beam):
    raw = np.arange(4 * 1024, dtype=float).reshape(4, 1024)
    out = fit_beam.subtract_clock_spurs(raw, 'box-air')
    np.testing.assert_array_equal(out[:, 768], raw[:, 768] - 2.65e4)
    others = np.arange(1024) != 768
    np.testing.assert_array_equal(out[:, others], raw[:, others])
    assert raw[0, 768] == 768                 # the input is not modified
    np.testing.assert_array_equal(
        fit_beam.subtract_clock_spurs(raw, 'box-gnd'), raw)
