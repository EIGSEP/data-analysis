"""HFSS, DPSS and PCA beam fits to the Marjum 07-17 transmitter raster.

A thin driver on eigsep_data.beam_mapping. The steps and model live in the
package; this script holds the campaign choices (raster window, pointing,
flags, tooth selection, site geometry) and writes the product in the layout of
derived/beam/empirical_raster_v0008-v0011:

1. Data: the elevation-sweep raster (07-17 20:26:00-21:28:40 UTC), box-air,
   RFANT rows with pointing_table quality 'ok' (commanded azimuth, IMU
   elevation), with isolated elevation glitches dropped, and only rows whose
   height era (curation/mode_table.jsonl, by source file) is ~91m: the raster's
   last minutes are of unknown height in the 2026-10-18 mode table.
2. Background under each tooth: tx_background.tooth_background (local DPSS,
   150 ns, FM excluded). Broadband dropouts are masked by the gap-ratio test;
   raster flags (sample flags and tooth spikes) are applied. First, the
   correlator's 187.5 MHz clock spur (CLOCK_SPURS) is subtracted from box-air's
   channel 768: the background masks the tooth and cannot see it (not in v0018
   and earlier; the 187.5 MHz tooth's mean amplitude drops by 0.8 %).
3. Geometry: highline pointing convention (psi = 142.164 deg). Antenna and
   transmitter positions are memo 002's adopted posterior means (--positions
   posterior-mean, the default from v0015), or the release's selected state
   (--positions release, v0013-v0014). --release picks the release: v0005 from
   v0014, v0004 for v0013; v0012 and earlier used the v0001 antenna and
   curation's transmitter. A joint scan finds the az offset and polarization
   centre, then fit_geometry refines the corrections. From v0015 the candidates are
   tx_fit.TILT_CANDIDATES (--geometry tilt): the elevation axle may tilt along the
   highline, and the transmitter stays where the site geometry puts it. v0012-v0014
   instead let the transmitter shift (--geometry legacy), and that shift stood in for
   the tilt, running to its bound along the line. On a pointing table with tilt_deg
   (v6), the IMU's tilt tau_IMU (weighted mean over the kept rows) and the lean
   tau_fit - tau_IMU are reported, with the fitted tilt's error from a delete-one-stripe
   jackknife of the selected candidate over the training stripes. --tilt fixed-imu
   holds the tilt at tau_IMU and fits the other corrections. From v0018 (CHB,
   2026-11-04) that is the default: the fitted tilt predicts the held-out stripes no
   better, so the lean is not resolved and not fitted. The fitted-tilt variant
   (--tilt fit) goes in <output>/variant_fitted_tilt; v0017 and earlier, on tables
   without tilt_deg, need --tilt fit. --tilt per-sample-imu takes the IMU's tilt on
   every row instead of its mean: the box rocks during the raster (v6 tilt_deg
   0.9 deg rms about its mean over the raster, down to 0.1 deg). The other corrections are fitted
   as with fixed-imu; params[5] is then 0 and diagnostics.npz holds the per-sample
   tilt (axle_tilt_deg). --elevation corrected adds the pointing table's
   el_offset_deg (v7: the IMU's fused output's lag term and sample-to-sample
   remainder about the accelerometer el on the raster) to el_deg in every fit after
   the coarse scan; every fitted row must have one, and diagnostics.npz holds it
   (el_offset_deg). The default, accelerometer, fits el_deg as before.
4. Beams: ell_max and a spectral basis (PCA or DPSS) from the normalized HFSS
   fields; JointBeamFit at prior weights 1e-2, 1e-3, 1e-4, chosen on the
   validation stripes, then refitted on all samples and exported. --penalty
   KIND=VALUE fixes a basis's weight instead (all three are still fitted and
   scored); v0017 fixes DPSS at 1e-2, because the rule's 1e-3 left the
   64-75 MHz exported beam several times HFSS's peak in unsampled directions.
   The DPSS delay half-width is the smallest that reproduces HFSS to 1 %;
   --dpss-halfwidth-ns fixes it instead. v0019 uses 15 ns (10 modes; the rule
   gives 12.5 ns, 8 modes): over the 64 teeth, held out, 10 modes predict
   better than 8 (fractional rms -0.0023 +- 0.0007 on validation stripes,
   -0.0018 +- 0.0005 on test stripes); 12 modes add 2.7 / 2.3 sigma, short of
   the 3 sigma the penalty rule asks, and predict worse on held-out teeth.

--concentration-min legacy uses the floor(2NW)+1 DPSS background of
v0009-v0011. The default (1e-6) represents smooth backgrounds correctly. The
generator of v0008-v0011 itself is kept as debug/fit_beam_legacy.py.
"""
from pathlib import Path
import argparse
import dataclasses
import hashlib
import json
import logging
import os
import subprocess
from datetime import datetime, timezone

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve()


def _campaign():
    from eigsep_data.paths import get_campaign_root
    return Path(os.path.abspath(get_campaign_root(required=True)))


CAMPAIGN = _campaign()
# Provenance paths are recorded relative to the workspace holding the campaign.
ROOT = CAMPAIGN.parent
POINT_TABLE = CAMPAIGN / 'curation/pointing_table.parquet'   # --pointing sets it
RELEASE = CAMPAIGN / 'imgs/fits/v0005_marjum_geometry/shared.json'   # --release sets it
POSITIONS = 'posterior-mean'      # --positions: 'posterior-mean' (memo 002's adopted values) or 'release'
MEMO002 = CAMPAIGN.parent / 'memos/memo-002-marjum-2026-07-geometry/tables/summary.json'
GEOMETRY = 'tilt'                 # --geometry: 'tilt' (tx_fit.TILT_CANDIDATES) or 'legacy' (GEOMETRY_CANDIDATES)
TILT = 'fixed-imu'                # --tilt: 'fixed-imu' (held at the IMU's, v6; v0018), 'per-sample-imu' or 'fit'
TILT_VARIANT = 'variant_fitted_tilt'   # where the fitted-tilt variant of a fixed-IMU-tilt product goes
HEIGHT_ERA = '~91m'                # the raster's era; rows of any other era are dropped
RASTER = ('2026-07-17 20:26:00', '2026-07-17 21:28:40')
# Correlator clock spurs in a tooth channel: a constant count that tooth_background, which masks
# every tooth, cannot see. Subtracted from the raw spectra before the background step. Measured on
# the calibrator visits bracketing this raster (RFAMB and RFNON dwells, P_c - mean(P_c+-1, P_c+-2));
# the error is the visit series' scatter transferred across the 343-min span they bracket.
CLOCK_SPURS = (dict(antenna='box-air', channel=768, freq_mhz=187.5, counts=2.65e4, sigma_counts=0.42e4,
                    source='calibrator visits 2026-07-17 19:19-19:44 and 07-18 01:26-02:57 UTC'),)
PSI_DEG = 142.164                 # highline direction, deg ccw from East (known_quantities v0001)
DF = 250.0 / 1024
FM_MHZ = (87.0, 108.5)
BACKGROUND_LIMITS_MHZ = (40.0, 249.5)
PENALTIES = (1e-2, 1e-3, 1e-4)
PENALTY_TOL = 0.01              # strongest converged penalty within 1% of the best validation
FIXED_PENALTY = {}                # --penalty KIND=VALUE overrides the rule for that basis
SOLVER_TOL = {}                   # --gtol / --ftol override L-BFGS-B's stopping tolerances (else its defaults)
DPSS_HALFWIDTH_NS = None          # --dpss-halfwidth-ns fixes the DPSS delay half-width (else the 1 % rule)
ELEVATION = 'accelerometer'       # --elevation: 'accelerometer' (el_deg) or 'corrected' (el_deg + el_offset_deg, v7)
log = logging.getLogger('fit_beam')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repo_root(path):
    out = subprocess.run(['git', '-C', str(Path(path).parent), 'rev-parse', '--show-toplevel'],
                         capture_output=True, text=True).stdout.strip()
    return Path(out) if out else None


def workspace_path(path):
    """Workspace-relative name for a recorded input, as in earlier products: a
    path under the campaign's workspace, else '<repository>/<path in it>'."""
    # abspath, not resolve: synced bulk inputs may be symlinks, recorded where
    # the workspace exposes them.
    path = Path(os.path.abspath(path))
    try:
        return str(path.relative_to(os.path.abspath(ROOT)))
    except ValueError:
        top = repo_root(path)
        common = subprocess.run(['git', '-C', str(top), 'rev-parse', '--git-common-dir'],
                                capture_output=True, text=True).stdout.strip()
        # The shared .git names the repository even from a worktree.
        return f'{(top / common).resolve().parent.name}/{path.relative_to(top)}'


def revision(repo):
    git = lambda *a: subprocess.run(['git', '-C', str(repo), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=git('rev-parse', '--short', 'HEAD'), branch=git('branch', '--show-current'),
                dirty=bool(git('status', '--porcelain', '--untracked-files=no')))


def reversal_glitches(el_deg, tol=15.0):
    """Isolated solved-elevation faults: a sample is good if at least 3 of its 4
    neighbours (+/-1, +/-2) lie within `tol` deg across the +/-180 wrap."""
    el = np.asarray(el_deg, float)
    close = np.zeros(el.size, int)
    for k in (-2, -1, 1, 2):
        d = np.abs((el - np.roll(el, k) + 180.0) % 360.0 - 180.0)
        d[slice(0, -k) if k < 0 else slice(-k, None)] = 0.0
        close += d <= tol
    return close < 3


def file_eras(files):
    """Height era of each raw file from curation/mode_table.jsonl ('' if no block holds it)."""
    rows = [json.loads(line) for line in open(CAMPAIGN / 'curation/mode_table.jsonl')]
    blocks = [(r['file_first'], r['file_last'], r.get('height_era') or '') for r in rows if 'file_first' in r]
    out = {}
    for f in set(files):
        out[f] = next((e for a, b, e in blocks if a <= f <= b), '')
    return np.array([out[f] for f in files], dtype=object)


def load_data(teeth, concentration_min):
    """Raster spectra, pointing and the background-subtracted teeth."""
    import eigsep_data
    import pyarrow.parquet as pq
    from eigsep_data import AntennaResolutionPolicy, MetadataIndex
    from eigsep_data.beam_mapping import tooth_background

    eigsep_data.set_campaign_root(CAMPAIGN)
    t0, t1 = [pd.Timestamp(s, tz='UTC').timestamp() for s in RASTER]
    policy = AntennaResolutionPolicy.load(CAMPAIGN / 'curation/antenna_resolution.json')
    bundle = MetadataIndex(CAMPAIGN / 'data').select(time=(t0, t1)).load_bundle(
        antenna='box-air', missing='skip', resolution_policy=policy)
    freq = np.asarray(bundle.freqs_mhz, float)
    assert np.allclose(freq, np.arange(1024) * DF)
    point_prov = json.loads(pq.read_schema(POINT_TABLE).metadata[b'eigsep_provenance'])
    # v3 (#28): v2.x left some elevation-glitch rows quality 'ok'. v4 (geometry release v0005)
    # has the same az, el and quality as v3 on every row. v5 makes the azimuth left-handed about
    # the boresight (memos 002/003): az_deg = (-az_deg of v4) mod 360, everything else the same.
    # The mount rotation below is unchanged, so on v5 it is the left-handed model of v4's az.
    # v6 keeps v5's az_deg, recomputes el_deg on the +/-180 deg wrap rows, and adds the IMU's
    # axle tilt (tilt_deg, tilt_sigma_deg). v7 adds el_fused_deg and the raster's el_offset_deg,
    # everything else the same; v8 corrects el_fused_deg across +/-180 deg. Fit on v5 to v8 only.
    assert point_prov['version'][:2] in ('v5', 'v6', 'v7', 'v8'), point_prov['version']
    columns = ['t_utc_s', 'az_deg', 'el_deg', 'quality', 'az_fused_deg']
    columns += [c for c in ('tilt_deg', 'tilt_sigma_deg', 'el_offset_deg')
                if c in pq.read_schema(POINT_TABLE).names]
    pointing = pq.read_table(POINT_TABLE, columns=columns,
                             filters=[('t_utc_s', '>=', t0 - 60), ('t_utc_s', '<=', t1 + 60)]).to_pandas()
    meta = bundle.meta.reset_index(drop=True).assign(t=lambda x: x.time_best.astype(float))
    j = pd.merge_asof(meta.sort_values('t').reset_index(names='bundle_row'), pointing.sort_values('t_utc_s'),
                      left_on='t', right_on='t_utc_s', direction='nearest', tolerance=.35)
    j = j[(j.quality == 'ok') & (j.rfswitch == 'RFANT')].reset_index(drop=True)
    era = file_eras(j.file.astype(str).to_numpy())
    at_height = era == HEIGHT_ERA
    n_off_height = int((~at_height).sum())
    j = j[at_height].reset_index(drop=True)
    glitch = reversal_glitches(j.el_deg.to_numpy())
    j = j[~glitch].reset_index(drop=True)
    raw = subtract_clock_spurs(bundle.data[j.bundle_row.to_numpy()], 'box-air')
    channels = np.asarray(sorted(teeth))
    fm = (freq > FM_MHZ[0]) & (freq < FM_MHZ[1])
    background = tooth_background(raw, freq, channels, exclude=fm, limits_mhz=BACKGROUND_LIMITS_MHZ,
                                  concentration_min=concentration_min).T
    tooth = raw[:, channels].T
    gap = 0.5 * (raw[:, channels - 4] + raw[:, channels + 4]).T
    ratio = gap / np.nanmedian(gap, axis=1)[:, None]
    good = (ratio > 1 / 1.5) & (ratio < 1.5) & np.isfinite(tooth - background)
    nan = np.full(len(j), np.nan)
    return dict(t=j.t.to_numpy(), az=j.az_deg.to_numpy(), el=j.el_deg.to_numpy(),
                tilt=j.tilt_deg.to_numpy() if 'tilt_deg' in j else nan,
                tilt_sigma=j.tilt_sigma_deg.to_numpy() if 'tilt_sigma_deg' in j else nan,
                el_offset=j.el_offset_deg.to_numpy() if 'el_offset_deg' in j else None,
                az_v1=j.az_fused_deg.to_numpy(), data=tooth - background, good=good, channels=channels,
                files=sorted(set(j.file.astype(str))), n_glitches=int(glitch.sum()), point_prov=point_prov,
                n_off_height=n_off_height)


def subtract_clock_spurs(raw, antenna, spurs=CLOCK_SPURS):
    """Raw spectra (nrow, nchan) with each of the antenna's clock spurs subtracted."""
    out = np.array(raw, float)
    for spur in spurs:
        if spur['antenna'] == antenna:
            out[:, spur['channel']] -= spur['counts']
    return out


def apply_flags(raw, flags):
    """Sample flags and tooth spikes from a raster_flags npz, aligned on time and channel."""
    with np.load(flags) as f:
        order = np.argsort(f['t'])
        pos = np.clip(np.searchsorted(f['t'][order], raw['t']), 0, len(order) - 1)
        near = order[np.where(abs(f['t'][order][pos] - raw['t']) <= 1e-5, pos, 0)]
        # A sample the flags product does not cover has no flag information; it is treated as
        # flagged. (raster_flags_v0001 was built on the pointing v2.0 selection; on v3 and later
        # the glitch filter keeps a few samples it did not.)
        covered = abs(f['t'][near] - raw['t']) <= 1e-5
        sample_flag = f['sample_flag'][near].astype(bool) | ~covered
        tooth_flag = np.zeros_like(raw['good'])
        fcol = {int(c): i for i, c in enumerate(f['channels'])}
        for i, c in enumerate(raw['channels']):
            if int(c) in fcol:
                tooth_flag[i] = f['tooth_flag'][fcol[int(c)], near].astype(bool)
        prov = json.loads(str(f['provenance']))
        prov['n_samples_not_covered'] = int((~covered).sum())
        return sample_flag, tooth_flag, prov


def imu_tilt(raw, data):
    """The IMU's axle tilt over the rows the fit keeps (any good fitted tooth): the
    1/sigma^2-weighted mean of the table's tilt_deg. Its error is the axis term, common
    to every row, in quadrature with the accelerometer noise averaged over the rows;
    the rows' scatter is reported beside it. None without a tilt column (v5)."""
    kept = (data.good & data.fit_channels[:, None]).any(axis=0)
    use = kept & np.isfinite(raw['tilt']) & np.isfinite(raw['tilt_sigma'])
    if not use.any():
        return None
    tilt, w = raw['tilt'][use], raw['tilt_sigma'][use] ** -2.0
    mean = float(np.sum(w * tilt) / np.sum(w))
    sigmas = raw['point_prov']['sensor_sigmas_deg']
    noise = float(sigmas['tilt_noise'] * np.sqrt(np.sum(w ** 2)) / np.sum(w))
    return dict(tau_deg=mean, sigma_deg=float(np.hypot(sigmas['tilt_axis'], noise)),
                sigma_axis_deg=float(sigmas['tilt_axis']), sigma_noise_of_mean_deg=noise,
                scatter_deg=float(np.sqrt(np.sum(w * (tilt - mean) ** 2) / np.sum(w))),
                n_rows=int(use.sum()), n_rows_kept=int(kept.sum()),
                rows='rows with at least one good fitted tooth; weights tilt_sigma_deg^-2',
                sigma_rule='hypot(tilt_axis, tilt_noise / sqrt(N_eff)) from the table\'s sensor_sigmas_deg')


def hold_tilt(model, raw, tau_imu, mode):
    """The model with the axle tilt a --tilt mode holds: tau_IMU (fixed-imu), the
    IMU's tilt_deg on every row (per-sample-imu), or none (fit: it is fitted)."""
    if mode == 'fit':
        return model
    assert tau_imu is not None, '--tilt %s needs a pointing table with tilt_deg (v6)' % mode
    if mode == 'fixed-imu':
        return dataclasses.replace(model, axle_tilt_deg=tau_imu['tau_deg'])
    tilt = np.asarray(raw['tilt'], float)
    assert np.all(np.isfinite(tilt)), '--tilt per-sample-imu needs tilt_deg on every row'
    return dataclasses.replace(model, axle_tilt_deg=tilt)


def hold_elevation(model, raw, mode):
    """The model with the elevation a --elevation mode uses, and its provenance:
    the table's el_deg (accelerometer: the model unchanged), or el_deg plus the
    table's el_offset_deg on every fitted row (corrected, pointing v7)."""
    if mode == 'accelerometer':
        return model, dict(mode=mode, column='el_deg')
    assert raw['el_offset'] is not None, '--elevation corrected needs a pointing table with el_offset_deg (v7)'
    offset = np.asarray(raw['el_offset'], float)
    assert np.all(np.isfinite(offset)), '--elevation corrected: %d fitted rows have no el_offset_deg' % (
        np.sum(~np.isfinite(offset)))
    table = raw['point_prov'].get('el_fused_v7', {}).get('el_offset', {})
    prov = dict(mode=mode, column='el_deg + el_offset_deg', n_samples=int(offset.size),
                mean_deg=float(offset.mean()), rms_deg=float(np.sqrt(np.mean(offset ** 2))),
                table_k_s=table.get('k_s'), table_k_sigma_s=table.get('k_sigma_s'))
    return dataclasses.replace(model, el_offset_deg=offset), prov


def tilt_jackknife(data, fields_teeth, model, name, free):
    """Delete-one-stripe jackknife of a geometry candidate over the training stripes:
    the candidate refitted with each training stripe left out, as fit_geometry fits it.
    Returns the tilt's jackknife standard error and the per-stripe fits."""
    import eigsep_data.beam_mapping as bm

    stripe = np.floor(((data.az_deg + 180) % 360) / 12.0).astype(int)    # tx_fit.stripe_split's stripes
    rows = []
    for k in np.unique(stripe[data.split == 0]):
        drop = dataclasses.replace(data, split=np.where(stripe == k, -1, data.split))
        p, _, _, _ = bm.fit_geometry(drop, fields_teeth, model, candidates=((name, free),))
        rows.append(dict(stripe=int(k), **dict(zip(bm.PARAM_NAMES, map(float, p)))))
    tau = np.array([r['axle_tilt_delta_deg'] for r in rows]) + model.axle_tilt_deg
    n = len(tau)
    return float(np.sqrt((n - 1) / n * np.sum((tau - tau.mean()) ** 2))), rows


def main(output, teeth_path, flags, bases, maxiter, concentration_min):
    import healpy as hp

    import eigsep_data.beam_mapping as bm
    from eigsep_data.beam_sim import DEFAULT_BEAM_PATH, read_beam

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(Path(teeth_path).read_text())
    raw = load_data(selection['channels'], concentration_min)
    if flags == 'none':
        # No raster flags: the fit a raster flags product is built on (build_raster_flags.py --reference).
        sample_flag, tooth_flag = np.zeros(len(raw['t']), bool), np.zeros_like(raw['good'])
        flag_prov = dict(version='none', n_samples_not_covered=0)
    else:
        sample_flag, tooth_flag, flag_prov = apply_flags(raw, flags)
    good = raw['good'] & ~sample_flag[None, :] & ~tooth_flag
    freqs = raw['channels'] * DF
    data = bm.ToothData(t=raw['t'], az_deg=raw['az'], el_deg=raw['el'], data=raw['data'], good=good,
                        channels=raw['channels'], freqs_mhz=freqs, split=bm.stripe_split(raw['az']))
    log.info('data %s teeth x %s samples; flags: %d samples, %d tooth spikes; %d rows off %s dropped',
             *data.data.shape, sample_flag.sum(), tooth_flag.sum(), raw['n_off_height'], HEIGHT_ERA)

    release = json.loads(RELEASE.read_text())
    ant = np.asarray(release['antenna_91m_era']['position_enu_m'], float)
    tx = np.asarray(release['transmitter']['recommended_for_propagation']['position_enu_m'], float)
    if POSITIONS == 'posterior-mean':
        # memo 002 adopts the v0005 posterior means; the release file still holds the selected state.
        assert release['release'] == 'v0005', 'memo 002 posterior means are for release v0005'
        summary = json.loads(MEMO002.read_text())
        ant, tx = (np.array([float(v) for v in str(summary[k]).split(',')]) for k in ('antAdopted', 'txAdopted'))
    log.info('positions (%s): antenna %s, transmitter %s', POSITIONS, ant, tx)
    hfields, _, hfreqs = read_beam(drop_last=False)
    hnorm, _, _ = bm.normalize_fields(hfields, hfreqs)
    fields_teeth = bm.interpolate_fields(hnorm, hfreqs, freqs)

    model, scan = bm.coarse_offset_alpha(data, fields_teeth, bm.TxGeometryModel(PSI_DEG, ant, tx))
    pd.DataFrame(scan).to_csv(output / 'az_offset_alpha_scan.csv', index=False)
    at_zero = min(r['normalized_rms'] for r in scan if r['az_offset_deg'] == 0.0)
    log.info('coarse az offset %+.0f, alpha %.0f (best at offset 0: %.4f)',
             model.az_offset_deg, model.alpha0_deg, at_zero)
    candidates = bm.TILT_CANDIDATES if GEOMETRY == 'tilt' else bm.tx_fit.GEOMETRY_CANDIDATES
    tau_imu = imu_tilt(raw, data)
    model = hold_tilt(model, raw, tau_imu, TILT)
    model, elevation = hold_elevation(model, raw, ELEVATION)
    if TILT != 'fit':
        # The tilt held at the IMU's (its mean, or per row), every other correction fitted.
        candidates = tuple((name, free) for name, free in candidates if 5 not in free)
    params, best_geometry, geometry_table, _ = bm.fit_geometry(data, fields_teeth, model, candidates=candidates)
    if TILT == 'fixed-imu':
        # Carry the held tilt in the corrections, where a fitted tilt is and where consumers
        # read it (diagnostics.npz params); the rotations are unchanged.
        params = params.copy()
        params[5] += model.axle_tilt_deg
        for row in geometry_table:
            row['axle_tilt_delta_deg'] += model.axle_tilt_deg
        model = dataclasses.replace(model, axle_tilt_deg=0.0)
    pd.DataFrame(geometry_table).to_csv(output / 'geometry_comparison.csv', index=False)
    tilt = dict(mode=TILT, geometry_model=best_geometry, tau_deg=float(params[5]), imu=tau_imu)
    if TILT == 'fixed-imu':
        variant = Path(os.path.abspath(output / TILT_VARIANT))
        try:
            variant = variant.relative_to(os.path.abspath(ROOT))
        except ValueError:
            pass
        tilt['configuration'] = 'tilt fixed at tau_IMU (pointing v6); the fitted-tilt variant is %s' % variant
    elif TILT == 'per-sample-imu':
        tilt.update(tau_deg=None, configuration='tilt per row from the IMU (pointing v6 tilt_deg; '
                                                'diagnostics.npz axle_tilt_deg), plus axle_tilt_delta_deg = 0')
    else:
        tilt['configuration'] = 'tilt fitted with the geometry candidates (--tilt fit)'
    free = dict(candidates)[best_geometry]
    if TILT == 'fit' and 5 in free:
        sigma, jackknife = tilt_jackknife(data, fields_teeth, model, best_geometry, free)
        pd.DataFrame(jackknife).to_csv(output / 'tilt_jackknife.csv', index=False)
        tilt.update(tau_sigma_deg=sigma, tau_sigma_rule='delete-one-stripe jackknife of the selected candidate '
                                                        'over the %d training stripes' % len(jackknife))
    if tau_imu is not None and 'tau_sigma_deg' in tilt:
        tilt.update(lean_deg=tilt['tau_deg'] - tau_imu['tau_deg'], lean_sigma_fit_deg=tilt['tau_sigma_deg'],
                    lean_sigma_deg=float(np.hypot(tilt['tau_sigma_deg'], tau_imu['sigma_deg'])),
                    lean_rule='tau_fit - tau_IMU; lean_sigma_deg = hypot(jackknife, tau_IMU sigma)')
    log.info('tilt %s', tilt)

    band = (float(freqs.min()) - DF, float(freqs.max()) + DF)
    first = max(0, np.searchsorted(hfreqs, band[0]) - 1)
    last = min(len(hfreqs), np.searchsorted(hfreqs, band[1]) + 1)
    native_f, native_fields = hfreqs[first:last], hnorm[first:last]
    lmax, sh, lmax_records = bm.select_lmax(native_fields)
    pd.DataFrame(lmax_records).to_csv(output / 'spatial_order.csv', index=False)
    train = data.split == 0
    baseline_power = bm.hfss_power(fields_teeth, data, model, params)
    baseline = bm.tooth_gains(baseline_power, data.data, data.good, train)[:, None] * baseline_power
    all_metrics = bm.score(data, baseline, 'hfss')
    descriptions, optimizations = {}, []
    theta, phi, _ = model.frame(data, params)
    coverage = np.bincount(hp.ang2pix(hp.npix2nside(hfields.shape[-1]), theta, phi),
                           minlength=hfields.shape[-1])
    for kind in bases:
        directory = output / kind
        directory.mkdir(exist_ok=True)
        if kind == 'pca':
            basis = bm.pca_basis(native_f, native_fields)
            np.savez_compressed(directory / 'spectral_basis.npz', kind=np.array('pca'), native_freqs=native_f,
                                native_modes=basis.A, singular_values=basis.singular_values)
            description = dict(kind='pca', modes=basis.nmodes,
                               construction='uncentered complex SVD; left singular vectors across frequency')
        else:
            fixed = {} if DPSS_HALFWIDTH_NS is None else dict(delays_ns=(DPSS_HALFWIDTH_NS,))
            basis = bm.DPSSSpectralBasis.from_fields(native_f, native_fields, freqs, **fixed)
            basis.save(directory / 'spectral_basis.npz')
            description = dict(kind='dpss', modes=basis.nmodes, delay_half_width_ns=basis.delay_halfwidth_ns,
                               grid_limits_mhz=[float(basis.grid[0]), float(basis.grid[-1])],
                               halfwidth_rule='smallest reaching 1 %' if DPSS_HALFWIDTH_NS is None
                               else 'fixed by --dpss-halfwidth-ns')
        pd.DataFrame(basis.records or []).to_csv(directory / 'basis_selection.csv', index=False)
        c0 = bm.initial_coefficients(basis, sh)
        fit = bm.JointBeamFit(data, model, params, lmax, basis, c0)
        trials = []
        for penalty in PENALTIES:
            coeff, gain, prediction, info = fit.fit(train, penalty, maxiter=maxiter, **SOLVER_TOL)
            records = bm.score(data, prediction, f'{kind}_lambda_{penalty:g}')
            validation = float(np.median([r['fractional_rms'] for r in records
                                          if r['split'] == 'validation' and r['used_for_beam_fit']]))
            info.update(basis=kind, stage='train', validation_median_rms=validation)
            trials.append((validation, coeff, gain, prediction, info))
            all_metrics.extend(records)
            optimizations.append(info)
            log.info('%s penalty %g: validation %.4f', kind, penalty, validation)
        # Validation differences between penalties are ~1% and the weakest penalty may stop at
        # maxiter, so take the strongest converged penalty whose validation is within PENALTY_TOL
        # of the best converged one. Picking the minimum let an unconverged 1e-4 trial, better by
        # 0.7%, change the 64-90 MHz beam by >100% on geometry v0005.
        converged = [entry for entry in trials if entry[4]['success']] or trials
        best = min(entry[0] for entry in converged)
        _, coeff, gain, heldout, selected = max(
            (entry for entry in converged if entry[0] <= best * (1 + PENALTY_TOL)),
            key=lambda entry: entry[4]['penalty'])
        rule = 'strongest converged within %g of the best validation' % PENALTY_TOL
        if kind in FIXED_PENALTY:
            _, coeff, gain, heldout, selected = next(
                entry for entry in trials if entry[4]['penalty'] == FIXED_PENALTY[kind])
            rule = 'fixed by --penalty'
        all_metrics.extend(bm.score(data, heldout, kind + '_heldout'))
        final_coeff, final_gain, final_prediction, final_info = fit.fit(
            np.ones(len(data.t), bool), selected['penalty'], initial=coeff, initial_gain=gain, maxiter=maxiter,
            **SOLVER_TOL)
        final_info.update(basis=kind, stage='all_sample_refit')
        optimizations.append(final_info)
        all_metrics.extend(bm.score(data, final_prediction, kind + '_refit'))
        export_gain, export_fields, export_freqs = bm.export_beam(
            directory / 'empirical_beam.npz', hfreqs, hnorm, basis, final_coeff, lmax, band, freqs, final_gain,
            sample_count=coverage,
            metadata=dict(geometry_parameters=params, geometry_parameter_names=np.array(bm.PARAM_NAMES),
                          status='exploratory; power-only phase ambiguity; unsampled directions prior-dependent'))
        idx = np.searchsorted(export_freqs, freqs)
        exported = export_gain[:, None] * bm.hfss_power(export_fields[idx], data, model, params)
        all_metrics.extend(bm.score(data, exported, kind + '_exported'))
        export_error = np.sqrt(np.sum(np.where(data.good, (exported - final_prediction) ** 2, 0), axis=1)
                               / np.sum(np.where(data.good, data.data ** 2, 0), axis=1))
        assert np.max(export_error[data.fit_channels]) < .01, export_error
        description.update(selected_penalty=selected['penalty'], penalty_rule=rule,
                           penalty_converged=bool(selected['success']), lmax=lmax,
                           max_export_prediction_error_relative_to_data=float(export_error.max()))
        descriptions[kind] = description
        np.savez_compressed(
            directory / 'diagnostics.npz', az=data.az_deg + model.az_offset_deg, az_table=data.az_deg,
            az_pointing_table_v1=raw['az_v1'], el=data.el_deg, t=data.t, data=data.data, good=data.good,
            split=data.split, channels=data.channels, freqs=freqs, arms=data.arms,
            fit_channels=data.fit_channels, el0_slew=np.zeros(len(data.t), bool), sample_flag=sample_flag,
            tooth_flag=tooth_flag, az_offset_deg=model.az_offset_deg, alpha0_deg=model.alpha0_deg,
            convention=np.array('highline'), psi_deg=PSI_DEG, hfss=baseline, empirical_heldout=heldout,
            empirical_refit=final_prediction, empirical_exported=exported, initial_coeff=c0, heldout_coeff=coeff,
            coeff=final_coeff, heldout_gain=gain, final_gain=final_gain, exported_gain=export_gain,
            params=params, spectral_at_teeth=basis.evaluate(freqs), spectral_at_hfss=basis.A,
            native_hfss_freqs=native_f,
            **({'axle_tilt_deg': model.axle_tilt_deg} if np.ndim(model.axle_tilt_deg) else {}),
            **({} if model.el_offset_deg is None else {'el_offset_deg': model.el_offset_deg}))
        pd.DataFrame(all_metrics).to_csv(output / 'metrics.csv', index=False)
        (output / 'optimization.json').write_text(json.dumps(optimizations, indent=2) + '\n')
    optimizations.append(dict(stage='geometry_tilt', basis=None, **tilt))
    (output / 'optimization.json').write_text(json.dumps(optimizations, indent=2) + '\n')

    import eigsep_base
    import eigsep_data
    inputs = [SOURCE, POINT_TABLE, DEFAULT_BEAM_PATH, RELEASE, CAMPAIGN / 'curation/mode_table.jsonl', Path(teeth_path),
              CAMPAIGN / 'curation/antenna_resolution.json']
    inputs += [] if flags == 'none' else [Path(flags)]
    inputs += [MEMO002] if POSITIONS == 'posterior-mean' else []
    inputs += [CAMPAIGN / 'data' / Path(f).name for f in raw['files']]
    artifacts = {str(p.relative_to(output)): digest(p) for p in output.rglob('*')
                 if p.is_file() and p.name not in ('provenance.json', 'README.md')}
    geometry = dict(zip(bm.PARAM_NAMES, map(float, params)))
    provenance = dict(
        status='exploratory', generator=workspace_path(SOURCE),
        geometry_release=dict(path=workspace_path(RELEASE), release=release['release']),
        positions=dict(source=POSITIONS, antenna_enu_m=ant.tolist(), transmitter_enu_m=tx.tolist(),
                       **({'path': workspace_path(MEMO002)} if POSITIONS == 'posterior-mean' else {})),
        geometry_candidates=GEOMETRY,
        pipeline='eigsep_data.beam_mapping (tx_background, tx_fit, beam_basis, tx_export)',
        pointing=raw['point_prov']['compact'],
        pointing_table=dict(path=workspace_path(POINT_TABLE), sha256=digest(POINT_TABLE),
                            version=raw['point_prov']['version']),
        tilt=tilt,
        elevation=elevation,
        pointing_rule='az_deg: commanded azimuth (motor counts plus one pot offset per anchor segment), '
                      'left-handed about the boresight from pointing table v5; el_deg: IMU'
                      + ('' if ELEVATION == 'accelerometer' else ', plus el_offset_deg (v7)'),
        convention='highline',
        rotation='v_ENU = Rz(psi) Ry(%s) Rx(el + %sel_zero_delta) Rz(az + az_offset + az_zero_delta) '
                 'v_body, psi = %.3f deg (eigsep_data.beam_mapping.TxGeometryModel)'
                 % ('tilt_deg + axle_tilt_delta' if TILT == 'per-sample-imu' else 'axle_tilt_delta',
                    '' if ELEVATION == 'accelerometer' else 'el_offset + ', PSI_DEG),
        az_offset_deg=model.az_offset_deg, alpha0_deg=model.alpha0_deg,
        table_az_zero_from_highline_deg=model.az_offset_deg + geometry['az_zero_delta_deg'],
        geometry=geometry, geometry_model=best_geometry,
        background=dict(method='local DPSS (eigsep_data.beam_mapping.tx_background)', halfwidth_ns=150.0,
                        window_mhz=48.0, excluded_mhz=list(FM_MHZ), limits_mhz=list(BACKGROUND_LIMITS_MHZ),
                        concentration_min=concentration_min if concentration_min is not None
                        else 'legacy floor(2NW)+1 modes (v0009-v0011)',
                        clock_spurs_subtracted=list(CLOCK_SPURS)),
        tooth_selection=dict(path=workspace_path(teeth_path), version=selection['version'],
                             channels=len(selection['channels'])),
        flags=dict(path=None if flags == 'none' else workspace_path(flags), version=flag_prov['version'],
                   samples=int(sample_flag.sum()), tooth_spikes=int(tooth_flag.sum()),
                   samples_not_covered=flag_prov['n_samples_not_covered']),
        spectral_bases=descriptions, lmax=lmax, band_mhz=list(band), raster_utc=list(RASTER),
        split='12 deg stripes of pointing-table azimuth (tx_fit.stripe_split)', maxiter=maxiter,
        solver_tolerances=dict(gtol=SOLVER_TOL.get('gtol'), ftol=SOLVER_TOL.get('ftol')),
        n_glitches=raw['n_glitches'],
        height_era=dict(kept=HEIGHT_ERA, n_rows_dropped=raw['n_off_height'],
                        source=workspace_path(CAMPAIGN / 'curation/mode_table.jsonl')),
        repositories={name: revision(repo_root(path)) for name, path in
                      (('data-analysis', SOURCE), ('eigsep_data', eigsep_data.__file__),
                       ('eigsep_base', eigsep_base.__file__), ('eigsep', RELEASE))},
        package_versions=dict(eigsep_data=getattr(eigsep_data, '__version__', None),
                              eigsep_base=eigsep_base.__version__),
        input_sha256={workspace_path(p): digest(p) for p in inputs},
        artifact_sha256=artifacts,
        caveats=['Power-only phase and circular-polarization ambiguities remain; coefficients are HFSS-regularized.',
                 'Commanded azimuth assumes the platform followed the motor; see curation/pointing_table.README.md.',
                 'Validation/test stripes are recomputed from commanded azimuth; not a fresh blind test.',
                 'Only %.1f-%.1f MHz is fitted. Other exported slices are normalized HFSS.' % band,
                 'All-sample refit/export scores are not independent validation.'])
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    log.info('completed %s', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True,
                        help='new product directory, e.g. marjum-2026-07/derived/beam/empirical_raster_v0012')
    parser.add_argument('--release', default='v0005', help='geometry release supplying antenna and transmitter')
    parser.add_argument('--positions', choices=['posterior-mean', 'release'], default='posterior-mean',
                        help="antenna and transmitter: memo 002's adopted posterior means, or the release file")
    parser.add_argument('--geometry', choices=['tilt', 'legacy'], default='tilt',
                        help='geometry candidates: axle tilt with the transmitter fixed, or the v0012-v0014 set')
    parser.add_argument('--pointing', default='curation/pointing_table.parquet',
                        help='pointing table (v5, v6 or v7): a path, or relative to the campaign')
    parser.add_argument('--tilt', choices=['fixed-imu', 'per-sample-imu', 'fit'], default='fixed-imu',
                        help="axle tilt: held at the IMU's mean (v6 tilt_deg; the v0018 configuration), the IMU's "
                             "on every row, or fitted with the geometry candidates (the variant; needed on v5)")
    parser.add_argument('--elevation', choices=['accelerometer', 'corrected'], default='accelerometer',
                        help="elevation: the table's el_deg, or el_deg + el_offset_deg (pointing v7; the fused "
                             "output's lag and sample-to-sample parts on the raster)")
    parser.add_argument('--teeth', default=str(CAMPAIGN / 'derived/beam/tooth_selection_v0002.json'))
    parser.add_argument('--flags', default=str(CAMPAIGN / 'derived/beam/raster_flags_v0002.npz'),
                        help="raster flags npz, or 'none' (the fit a flags product is built on)")
    parser.add_argument('--bases', nargs='+', choices=['dpss', 'pca'], default=['dpss', 'pca'])
    parser.add_argument('--maxiter', type=int, default=3000)
    parser.add_argument('--gtol', type=float, default=None,
                        help="L-BFGS-B gradient tolerance (default: eigsep_data's 1e-6)")
    parser.add_argument('--ftol', type=float, default=None,
                        help="L-BFGS-B relative objective tolerance (default: eigsep_data's 1e-9)")
    parser.add_argument('--concentration-min', default='1e-6',
                        help="DPSS background mode cutoff; 'legacy' for the floor(2NW)+1 modes of v0009-v0011")
    parser.add_argument('--penalty', action='append', default=[], metavar='KIND=VALUE',
                        help='fix a basis\'s prior weight (one of %s) instead of the selection rule' % (PENALTIES,))
    parser.add_argument('--dpss-halfwidth-ns', type=float, default=None,
                        help='DPSS delay half-width (ns); default: the smallest that reproduces HFSS to 1 %%')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    cmin = None if args.concentration_min == 'legacy' else float(args.concentration_min)
    RELEASE = CAMPAIGN / f'imgs/fits/{args.release}_marjum_geometry/shared.json'
    POSITIONS, GEOMETRY, TILT = args.positions, args.geometry, args.tilt
    POINT_TABLE = CAMPAIGN / args.pointing
    DPSS_HALFWIDTH_NS, ELEVATION = args.dpss_halfwidth_ns, args.elevation
    SOLVER_TOL.update({k: v for k, v in (('gtol', args.gtol), ('ftol', args.ftol)) if v is not None})
    for item in args.penalty:
        kind, value = item.split('=')
        assert kind in ('dpss', 'pca') and float(value) in PENALTIES, item
        FIXED_PENALTY[kind] = float(value)
    main(args.output, args.teeth, args.flags, tuple(args.bases), args.maxiter, cmin)
