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
