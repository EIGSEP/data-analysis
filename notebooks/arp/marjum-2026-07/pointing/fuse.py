"""Fuse the Marjum 2026-07 pointing streams into an az/el/height timeline.

Sensor roles for this campaign (established empirically, see MEMO):

``potmon.pot_az_angle``
    The **only** absolute azimuth available in the 07-17/18 window --
    ``imu_az`` returns ``status='error'`` for 100% of samples.  Noisy:
    sigma ~1.73 deg measured from platform-static runs.  ``pot_az_near_rail``
    never asserts, and the calibration slope/intercept are constant, so it is
    unbiased but coarse.

``motor.az_pos`` / ``motor.el_pos``
    Smooth and finely quantised (0.0159 deg/step) but **relative** and
    unreliable open-loop: the motor-vs-pot offset jumps by up to 45 deg at
    discrete slip/re-home events, and loses 27.4 deg in a single 12.3-min
    episode during the 07-17 scan (20:41:24-20:53:43, -133 deg/hr) while
    tracking the command to within a few degrees either side of it.
    Used for short-term motion only, never as an absolute angle.

``imu_el.el_deg``
    Gravity-referenced absolute elevation, sigma ~0.24 deg, validated against
    ``imu_elevation_deg(accel)`` (median diff 0.016 deg) with
    ``|accel|`` = 9.838 +/- 0.091 m/s^2.  The authority on elevation, and the
    only sensor that reveals the EL drive failure.  Since v6 the table's
    elevation is recomputed from the averaged ``imu_el.accel_*`` through the
    firmware calibration (the recorder's linear mean of ``el_deg`` breaks near
    +/-180 deg), and the same reading gives the axle's tilt; see the v6 block
    below ``EXTRAPOLATION_POLICY``.

``lidar.distance_m``
    Platform-mounted rangefinder, not a continuous altimeter: 77% of finite
    readings are the exact out-of-range sentinel 250.00 m, and ground returns
    only occur when the feed points down (el ~75-90 deg).  Used to *check*
    height during the 01:32-01:41 sweeps, not to track it.

Fusion strategy
---------------
Azimuth uses a complementary filter rather than a weighted mean: the motor
supplies relative motion, the potentiometer supplies the absolute level via a
robust rolling median of ``pot - motor`` computed **within** slip segments so
a slip event is never smoothed across.  This keeps the motor's fine structure
(the 5 deg scan steps) while cutting the 1.73 deg pot noise by ~sqrt(N).

Elevation is taken directly from the IMU where available; the motor adds
nothing, being both noisier in absolute terms and outright false after the EL
drive fails.
"""

from __future__ import annotations

import numpy as np

MOTOR_DEG_PER_STEP = 180.0 / 1.13e4

# Measured sensor noise (deg, 1-sigma), from platform-static runs in-window.
POT_AZ_SIGMA = 1.73
IMU_EL_SIGMA = 0.24
MOTOR_QUANT_SIGMA = MOTOR_DEG_PER_STEP / np.sqrt(12.0)

# Irreducible azimuth error floor: genuine platform sway on the 91 m tether
# plus residual slip drift inside the smoothing window.  Calibrated from the
# scatter of the fused azimuth across 52 scan plateaus where the commanded
# azimuth was provably constant (observed 0.408 deg; white-noise model alone
# predicts 0.176 deg), so this is a held-out validation residual against a
# known-constant truth, not the training residual of the filter.
AZ_FLOOR_SIGMA = float(np.sqrt(0.4078 ** 2 - 0.176 ** 2))  # ~0.368 deg

# LIDAR out-of-range sentinel and plausible-ground-return band (m).
LIDAR_SENTINEL = 250.0
LIDAR_MIN_VALID = 20.0
LIDAR_MAX_VALID = 200.0

# Quality flag bits.
FLAG_OK = 0
FLAG_NO_METADATA = 1 << 0       # correlator file carries no metadata group
FLAG_AZ_NO_POT = 1 << 1         # no absolute azimuth reference this sample
FLAG_AZ_SLIP_EVENT = 1 << 2     # within a motor az slip/re-home transient
FLAG_EL_NO_IMU = 1 << 3         # elevation from motor only, unvalidated
FLAG_EL_STUCK = 1 << 4          # EL drive commanding but antenna not moving
FLAG_UNCOMMANDED = 1 << 5       # antenna moving with no motor command
FLAG_NO_ESTIMATE = 1 << 6       # no sensor available; value is NaN, NOT filled
FLAG_HEIGHT_ASSUMED = 1 << 7    # height nominal, not measured at this sample
FLAG_EL_POST_FAILURE = 1 << 8   # at/after the EL drive failure; el is parked
FLAG_AZ_SLIP_RAMP = 1 << 9      # sustained az slip: platform losing ground to motor
FLAG_EL_SOLUTION_GLITCH = 1 << 10  # elevation slew faster than the drive can move
FLAG_AZ_POT_DIVERGES = 1 << 11  # pot disagrees with commanded az by > AZ_DIVERGE_DEG
FLAG_AZ_SLEW = 1 << 12          # inside a large az slew; platform may lag or slip
FLAG_AZ_FUSED_FALLBACK = 1 << 13  # no commanded az (no motor / no anchor); v1 fused az used
FLAG_IMU_NOT_QUASI_STATIC = 1 << 14  # | |a|/g - 1 | > QUASI_STATIC_TOL: tilt and el not static
FLAG_EL_WRAP_CORRECTED = 1 << 15  # v6 el_deg differs from the firmware mean by > EL_WRAP_FIX_DEG
FLAG_EL_UNDEFINED_TILT = 1 << 16  # |tilt_deg| > EL_UNDEFINED_TILT_DEG: gravity near the axle
FLAG_FUSED_WRAP_RECONSTRUCTED = 1 << 17  # fused roll/yaw reconstructed across +/-180 (linear-mean straddle)
FLAG_FUSED_WRAP_UNRESOLVED = 1 << 18  # fused roll/yaw straddle not reconstructed: recorded value kept

FLAG_NAMES = {
    FLAG_NO_METADATA: "NO_METADATA",
    FLAG_AZ_NO_POT: "AZ_NO_POT",
    FLAG_AZ_SLIP_EVENT: "AZ_SLIP_EVENT",
    FLAG_EL_NO_IMU: "EL_NO_IMU",
    FLAG_EL_STUCK: "EL_STUCK",
    FLAG_UNCOMMANDED: "UNCOMMANDED_MOTION",
    FLAG_NO_ESTIMATE: "NO_ESTIMATE",
    FLAG_HEIGHT_ASSUMED: "HEIGHT_ASSUMED",
    FLAG_EL_POST_FAILURE: "EL_POST_FAILURE",
    FLAG_AZ_SLIP_RAMP: "AZ_SLIP_RAMP",
    FLAG_EL_SOLUTION_GLITCH: "EL_SOLUTION_GLITCH",
    FLAG_AZ_POT_DIVERGES: "AZ_POT_DIVERGES",
    FLAG_AZ_SLEW: "AZ_SLEW",
    FLAG_AZ_FUSED_FALLBACK: "AZ_FUSED_FALLBACK",
    FLAG_IMU_NOT_QUASI_STATIC: "IMU_NOT_QUASI_STATIC",
    FLAG_EL_WRAP_CORRECTED: "EL_WRAP_CORRECTED",
    FLAG_EL_UNDEFINED_TILT: "EL_UNDEFINED_TILT",
    FLAG_FUSED_WRAP_RECONSTRUCTED: "FUSED_WRAP_RECONSTRUCTED",
    FLAG_FUSED_WRAP_UNRESOLVED: "FUSED_WRAP_UNRESOLVED",
}

# Commanded azimuth (v2). The az and el drives never run together and are
# locked when idle, and on 07-17 the platform followed the motor through a
# 27 deg potentiometer slip (beam fits: unfitted HFSS held-out test RMS 0.071
# with commanded az against 0.197 with the fused az). Motor counts give the
# motion; the pot sets one absolute offset per anchor segment.
#   - A stretch is a run of motor samples with no gap > STRETCH_GAP_S and no
#     count jump > REHOME_JUMP_DEG between samples (re-homes).
#   - A big slew is a run of consecutive moving samples spanning more than
#     BIG_SLEW_DEG. The 5 deg scan steps never qualify. The platform can slip
#     during a big slew, so each one starts a new anchor segment; its own rows
#     belong to that segment and carry AZ_SLEW.
#   - The segment's offset is the median of pot - motor over its first
#     ANCHOR_WINDOW_S after the slew (slew rows excluded), falling back to the
#     whole segment when that window holds fewer than ANCHOR_MIN_SAMPLES.
STRETCH_GAP_S = 5.0
REHOME_JUMP_DEG = 10.0
BIG_SLEW_DEG = 20.0
ANCHOR_WINDOW_S = 600.0
ANCHOR_MIN_SAMPLES = 20
AZ_DIVERGE_DEG = 6.0

# Sustained-slip detector. AZ_SLIP_EVENT catches *steps* in the motor-vs-pot
# offset and is blind to *ramps* -- which is how it missed both events that
# actually moved the 07-17 scan off its commanded grid (a ~70 s startup
# transient worth +8.7 deg, and the 12.3-min episode worth -27.4 deg).
# A +/-60 s window separates the episode (median 133 deg/hr) from the quiet
# phase (p95 50 deg/hr) by 2.6x; shorter windows are swamped by the
# platform's per-step lag behind the motor, longer ones blur the episode.
SLIP_RAMP_HALF_S = 60.0
SLIP_RAMP_DEG_PER_HR = 90.0

# Unphysical-elevation-slew detector (beam-analyst, beam_metric_outliers_
# checkpoint.ipynb / detect_el_slew_glitch.py). In the post-EL-failure wrap
# cluster the antenna is parked at el ~ +/-180 and the IMU elevation solver
# intermittently emits a single spurious sample at |el| ~ 59-60 (or ~0) before
# returning to the park -- 42 of 45 such samples in the 07-17/18 beam-scan
# window have an immediate same-file neighbour at |el| > 150, and the
# implied slew rate (p90 ~220 deg/s) is far beyond anything the drive can
# do. Commanded scan slew is ~5 deg/s (campaign p99 of the
# in-file rate); 20 deg/s is 4x that and sits in a sparse valley between real
# motion and the glitch population (counts barely move between the 20, 30
# and 50 deg/s thresholds). None of the existing flags catch these: they pass
# as quality=="ok" with no UNCOMMANDED_MOTION. Since v3 the flag itself sets
# quality "suspect" (build_table.py).
#
# Scope caveat: the wrap-cluster mechanism is established for the
# post-EL-failure era. Applied campaign-wide, pre-failure firings of this
# same criterion are a different, less-understood population (they rarely
# show the |el|~59 signature and are mostly already quality=="suspect" for
# other reasons) -- so this flag is named and thresholded by its criterion
# ("elevation solution moved faster than the drive can"), not by the park
# mechanism, and consumers working pre-failure data should not assume it
# means the specific wrap-park glitch.
EL_SLEW_MAX_DEG_S = 20.0
EL_SLEW_DT_MIN_S = 0.1
EL_SLEW_DT_MAX_S = 2.0

# v0 never extrapolates: where no sensor supports a sample the value is NaN
# and FLAG_NO_ESTIMATE is set.  A gap flag is preferable to a smooth fit
# through absent data.
EXTRAPOLATION_POLICY = "none: unsupported samples are NaN + NO_ESTIMATE"

# v6: elevation and the axle's tilt from the averaged imu_el accelerations.
#
# The recorder averages every float metadata field over the samples of one
# integration with a linear mean (eigsep_observing io._avg_sensor_values).
# Near el = +/-180 deg the firmware's imu_el.el_deg samples of +179.9 and
# -179.9 average to ~0 (or ~+/-60 with three samples): those are the
# EL_SOLUTION_GLITCH rows of the post-failure park. The averaged
# accelerations are vectors and unaffected, so v6 recomputes el from them
# with the firmware's own calibration (picohost.imu_geometry: precondition,
# then el = atan2(g_y, g_z) with g = M u), which is what the firmware
# computes per sample before the recorder averages it.
#
# The same reading carries the component the firmware discards: along the
# axle, u . n = sin(tau), the axle's tilt from horizontal. n is the normal of
# the plane the 07-17 raster's readings trace as the box turns about the
# axle (picohost.imu_geometry.fit_plane_normal; sensor frame, n_x > 0).
# tilt_sigma_deg carries the axis's uncertainty, IMU_TILT_AXIS_SIGMA, in
# quadrature with the accelerometer noise: the 07-17 raster and 07-18
# re-raise plane normals agree to 0.06 deg; 0.15 deg allows for the raster's
# 20:54-21:01 dip and a common-method bias. The firmware's 07-09 lab
# calibration axis, -M[0], is 0.46 deg away (a different hang, fitted to the
# motor angles assuming zero tilt); it is not a field uncertainty (private
# notebook 035; CHB, 2026-11-04).
#
# The sign: TILT_SIGN = +1 makes tilt_deg the tau of
# eigsep_data.beam_mapping.TxGeometryModel (Rz(psi) Ry(tau) Rx(el) Rz(az)).
# The calibration cannot fix it, since it depends on the BNO08x's
# accelerometer convention (specific force or gravity); it is fixed by the
# radio data: the IMU-free raster beam fit (empirical_raster_v0017) prefers
# tau = +4.74 deg, and +1 gives the raster +5.9 deg from the IMU, -1 gives
# -5.9 deg. If the BNO08x RVC convention is confirmed, record it here.
TILT_SIGN = +1
IMU_TILT_AXIS_SIGMA = 0.15
# Quasi-static: the reading is gravity alone to 2 % (|a| against standard
# gravity). Beyond it the box accelerates (a swing or a slew inside the
# integration), and neither tilt_deg nor el_deg is a static angle: those
# rows are quality 'suspect' (hauling, handling, the 07-18 fall). The test
# sees vertical acceleration only; horizontal acceleration enters |a| at
# second order.
QUASI_STATIC_TOL = 0.02
# A v6 el_deg that differs from the firmware mean (the v5 value) by more than
# this is a wrap correction (FLAG_EL_WRAP_CORRECTED). Elsewhere the two agree
# to ~0.01 deg on static rows.
EL_WRAP_FIX_DEG = 1.0
# el = atan2(g_y, g_z) is the angle of gravity's projection on the plane
# normal to the axle, whose length is cos(tilt). Beyond this tilt gravity
# lies within 30 deg of the axle, the projection is under half of g, and
# the angle is ill-conditioned (07-13 18:37-18:45 at 2 m: tilt 11 -> 88 deg
# during handling on the ground): FLAG_EL_UNDEFINED_TILT, quality 'suspect'.
EL_UNDEFINED_TILT_DEG = 60.0
# The axle fit: the 07-17 raster, the window of the reference beam fit
# empirical_raster_v0017 (its provenance raster_utc), height era ~91m, the
# only era whose elevation covers the full circle with the axle unchanged.
# Rows enter if quasi-static and their v6 el is within RASTER_EL_CONSIST_DEG
# of the firmware's (wrap glitches out, as in notebook 035).
RASTER_UTC = ("2026-07-17 20:26:00", "2026-07-17 21:28:40")
RASTER_ERA = "~91m"
RASTER_EL_CONSIST_DEG = 5.0
RASTER_MIN_ROWS = 1000
# v7: the fused elevation and the raster's elevation offset.
#
# The BNO08x's fused output (imu_el yaw, pitch, roll; the recorder's linear
# mean over an integration, like every float field) integrates the gyro,
# while the averaged acceleration reads apparent gravity, which follows the
# suspension and so misses most of the box's sway. The fused angles
# describe R = Rz(-yaw) Rx(pitch) Ry(roll), sensor to world (the
# convention that best matches the measured acceleration on the raster's
# quasi-static rows); the fused gravity in the sensor frame is R's third
# row, (-cos p sin r, sin p, cos p cos r), independent of yaw, and
# el_fused = atan2(g_y, g_z) with g = M f, the firmware calibration's M.
#
# On the 07-17 raster, d = el_fused - el_deg is split as
#   d = c + k * rate + L(el, direction) + r,
# c the raster mean, rate the elevation rate of el_deg (deg/s, central
# differences in time), k a fitted lag (least squares on the raster rows),
# L the mean of d - c - k * rate in EL_OFFSET_BIN_DEG bins of el_deg per
# sweep direction (the elevation-locked profile; it carries a twice-per-turn
# calibration term and is degenerate with a beam model's errors along el),
# and r the sample-to-sample remainder. el_offset_deg = k * rate + r: the
# fused output's time behaviour, with the accelerometer's zero and
# el-dependent calibration kept (the raster beam fit's elevation zero takes
# c). It is defined on the raster only: elsewhere el hardly moves (under
# 1.2 % of rows per height era move faster than 1 deg/s, filling at most 15
# of the 72 el bins), so neither k nor L is separable from c there.
EL_OFFSET_BIN_DEG = 5.0
EL_OFFSET_JACKKNIFE_BLOCKS = 64   # contiguous blocks for k's error (~1 min)
# The recorder's linear mean of a fused angle over an integration whose
# samples straddle +/-180 deg lands 90-180 deg from its neighbours. A row
# straddles if |angle - its local circular median| > FUSED_WRAP_DEV_DEG,
# with that median within FUSED_WRAP_REF_DEG of +/-180, the median taken
# over FUSED_WRAP_WINDOW reporting rows (11 s at 0.537 s).
FUSED_WRAP_DEV_DEG = 85.0
FUSED_WRAP_REF_DEG = 30.0
FUSED_WRAP_WINDOW = 21
# With k of the integration's n records on the far side of the wrap, the
# linear mean is the true circular mean minus 360 k / n, exactly. The IMU
# reports 2 or 3 records per integration here, so a straddling row reads
# 0 deg (n = 2) or +/-60 deg (n = 3) plus the true angle's offset from
# +/-180, and adding 180 or +/-120 deg gives the true mean from the row's own
# value. The value must lie within FUSED_WRAP_TOL_DEG of 0 or +/-60: under
# half the 24 deg from +/-60 to the next split, 2 of 5 records at +/-36.
# The neighbours only confirm the branch: the clean rows on either side are
# at most FUSED_WRAP_MAX_SPAN_S apart (no gap in the record) and at least one
# is within FUSED_WRAP_REF_DEG of the result. Other rows stay as recorded.
FUSED_WRAP_TOL_DEG = 10.0
FUSED_WRAP_MAX_SPAN_S = 3.5
# Accelerometer noise in tilt: from rows whose el moves < STATIC_EL_STEP_DEG
# against both same-file neighbours (static), the robust scatter of the
# row-to-row change of u . n, divided by sqrt(2).
STATIC_EL_STEP_DEG = 0.1


def imu_unit(accel, bias):
    """Preconditioned unit accelerations, (n, 3), NaN where unusable.

    ``picohost.imu_geometry.precondition`` (subtract the calibration bias,
    normalise) on every row whose three components are finite and whose
    norm is non-zero (a faulted IMU streams [0, 0, 0]).
    """
    from picohost import imu_geometry

    a = np.asarray(accel, float)
    out = np.full(a.shape, np.nan)
    ok = np.isfinite(a).all(axis=1)
    ok[ok] = np.linalg.norm(a[ok] - np.asarray(bias, float), axis=1) > 1e-9
    if ok.any():
        out[ok] = imu_geometry.precondition(a[ok], bias)
    return out


def el_from_unit(u, M):
    """Elevation (deg) per row: ``atan2(g_y, g_z)``, ``g = M u``.

    The vectorised ``picohost.imu_geometry.el_from_imu``, wrapped into
    [-180, 180) like the rest of the table; NaN where ``u`` is.
    """
    g = np.asarray(u, float) @ np.asarray(M, float).T
    return wrap180(np.degrees(np.arctan2(g[:, 1], g[:, 2])))


def axle_normal(u):
    """The rotation axis of unit readings, sensor frame, with n_x > 0.

    ``picohost.imu_geometry.fit_plane_normal`` (smallest PCA axis).
    """
    from picohost import imu_geometry

    u = np.asarray(u, float)
    u = u[np.isfinite(u).all(axis=1)]
    n = np.asarray(imu_geometry.fit_plane_normal(u), float)
    return n * np.sign(n[0])


def axle_tilt(u, n, sign=TILT_SIGN):
    """The axle's tilt from horizontal per row, deg: ``s asin(u . n)``."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    return sign * np.degrees(np.arcsin(np.clip(np.asarray(u, float) @ n,
                                               -1.0, 1.0)))


def quasi_static(accel, tol=QUASI_STATIC_TOL, g=9.80665):
    """True where | |a|/g - 1 | <= tol; False where a is not finite."""
    a = np.asarray(accel, float)
    mag = np.linalg.norm(a, axis=1)
    out = np.zeros(a.shape[0], bool)
    ok = np.isfinite(mag)
    out[ok] = np.abs(mag[ok] / g - 1.0) <= tol
    return out


def static_rows(el_deg, file_index, step_deg=STATIC_EL_STEP_DEG):
    """Rows whose el moves < ``step_deg`` against both same-file neighbours."""
    el = np.asarray(el_deg, float)
    fi = np.asarray(file_index)
    d = np.abs(wrap180(np.diff(el)))
    ok = (fi[1:] == fi[:-1]) & np.isfinite(d) & (d < step_deg)
    out = np.zeros(el.size, bool)
    out[1:-1] = ok[:-1] & ok[1:]
    return out


def tilt_noise_deg(u, n, static, file_index):
    """Accelerometer noise of one row's tilt, deg (see STATIC_EL_STEP_DEG).

    The robust scatter (1.4826 MAD) of the change of ``u . n`` between
    consecutive static rows of one file, over sqrt(2). Returns
    ``(sigma_deg, n_pairs)``; NaN with fewer than 100 pairs.
    """
    x = np.asarray(u, float) @ (np.asarray(n, float) / np.linalg.norm(n))
    fi = np.asarray(file_index)
    st = np.asarray(static, bool)
    pair = st[1:] & st[:-1] & (fi[1:] == fi[:-1])
    d = np.diff(x)[pair]
    d = d[np.isfinite(d)]
    if d.size < 100:
        return float("nan"), int(d.size)
    mad = 1.4826 * np.median(np.abs(d - np.median(d)))
    return float(np.degrees(mad / np.sqrt(2.0))), int(d.size)


def wrap180(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def wrap360(x):
    return np.asarray(x, float) % 360.0


def fused_gravity(pitch_deg, roll_deg):
    """Unit gravity in the sensor frame from the fused angles, (n, 3).

    The third row of R = Rz(-yaw) Rx(pitch) Ry(roll) (v7 block above):
    ``(-cos p sin r, sin p, cos p cos r)``; yaw does not enter.
    """
    p = np.radians(np.asarray(pitch_deg, float))
    r = np.radians(np.asarray(roll_deg, float))
    return np.column_stack([-np.cos(p) * np.sin(r), np.sin(p),
                            np.cos(p) * np.cos(r)])


def el_fused(pitch_deg, roll_deg, M):
    """The fused elevation (deg): ``el_from_unit`` of the fused gravity."""
    return el_from_unit(fused_gravity(pitch_deg, roll_deg), M)


def _rolling(x, window, reduce, min_count=3, chunk=1 << 18):
    """Centred rolling ``reduce`` (a nan-aware numpy reduction) over
    ``window`` rows, NaN where fewer than ``min_count`` are finite."""
    from numpy.lib.stride_tricks import sliding_window_view

    x = np.asarray(x, float)
    half = window // 2
    win = sliding_window_view(np.pad(x, half, constant_values=np.nan),
                              window)
    out = np.full(x.size, np.nan)
    for i0 in range(0, x.size, chunk):
        w = win[i0:i0 + chunk]
        ok = np.isfinite(w).sum(axis=1) >= min_count
        if ok.any():
            out[i0:i0 + chunk][ok] = reduce(w[ok], axis=1)
    return out


def wrap_straddle(angle_deg, valid, window=FUSED_WRAP_WINDOW,
                  dev_deg=FUSED_WRAP_DEV_DEG, ref_deg=FUSED_WRAP_REF_DEG):
    """Rows whose recorded fused angle straddled +/-180 deg (v7 block).

    Over the ``valid`` rows in order: the angle about its circular running
    mean, minus that deviation's running median, larger than ``dev_deg``,
    where the local circular median (mean plus median deviation) is within
    ``ref_deg`` of +/-180. False on rows not ``valid``.
    """
    x = wrap180(np.asarray(angle_deg, float))
    idx = np.flatnonzero(np.asarray(valid, bool) & np.isfinite(x))
    out = np.zeros(x.size, bool)
    if idx.size == 0:
        return out
    a = np.radians(x[idx])
    mean = np.degrees(np.arctan2(_rolling(np.sin(a), window, np.nanmean),
                                 _rolling(np.cos(a), window, np.nanmean)))
    d = wrap180(x[idx] - mean)
    med = _rolling(d, window, np.nanmedian)
    dev = np.abs(wrap180(d - med))
    ref = wrap180(mean + med)
    out[idx] = (dev > dev_deg) & (np.abs(ref) > 180.0 - ref_deg)
    return out


def _straddle_runs(x, t, bad, max_span_s=FUSED_WRAP_MAX_SPAN_S):
    """``(i0, i1)`` of each run of ``bad`` rows whose clean neighbours, rows
    ``i0 - 1`` and ``i1``, exist and are at most ``max_span_s`` apart."""
    return [(i0, i1) for i0, i1 in _runs(bad)
            if i0 > 0 and i1 < x.size and t[i1] - t[i0 - 1] <= max_span_s]


def reconstruct_straddle(angle_deg, t, valid, straddle,
                         tol_deg=FUSED_WRAP_TOL_DEG,
                         ref_deg=FUSED_WRAP_REF_DEG):
    """The true circular mean of straddling rows, from their own values.

    ``straddle`` is ``wrap_straddle``'s mask over the same ``valid`` rows;
    the rule is in the wrap block above. Returns ``(angle, done)``: ``done``
    marks the reconstructed rows, and every other row of ``angle`` is as
    recorded.
    """
    out = np.array(angle_deg, float)
    done = np.zeros(out.size, bool)
    idx = np.flatnonzero(np.asarray(valid, bool) & np.isfinite(out))
    x, ts = wrap180(out[idx]), np.asarray(t, float)[idx]
    split = np.array([0.0, 60.0, -60.0])        # 1 of 2; 1 of 3; 2 of 3
    near = split[np.abs(x[:, None] - split).argmin(axis=1)]
    true = wrap180(x - near + 180.0)
    for i0, i1 in _straddle_runs(x, ts, np.asarray(straddle, bool)[idx]):
        for i in range(i0, i1):
            off = np.abs(wrap180(true[i] - x[[i0 - 1, i1]])).min()
            if abs(x[i] - near[i]) <= tol_deg and off <= ref_deg:
                out[idx[i]], done[idx[i]] = true[i], True
    return out, done


def interpolate_straddle(angle_deg, t, valid, straddle):
    """Check on ``reconstruct_straddle``: straddling rows interpolated in
    time, across the wrap, between the clean rows on either side.

    It does not use the rows' own values. NaN on every other row, and where
    either neighbour is over FUSED_WRAP_REF_DEG from +/-180.
    """
    x = wrap180(np.asarray(angle_deg, float))
    out = np.full(x.size, np.nan)
    idx = np.flatnonzero(np.asarray(valid, bool) & np.isfinite(x))
    x, ts = x[idx], np.asarray(t, float)[idx]
    for i0, i1 in _straddle_runs(x, ts, np.asarray(straddle, bool)[idx]):
        a, b = x[i0 - 1], x[i1]
        if min(abs(a), abs(b)) >= 180.0 - FUSED_WRAP_REF_DEG:
            frac = (ts[i0:i1] - ts[i0 - 1]) / (ts[i1] - ts[i0 - 1])
            out[idx[i0:i1]] = wrap180(a + frac * wrap180(b - a))
    return out


def el_rate(el_deg, t):
    """d el / dt (deg/s) by central differences over the finite rows."""
    el = np.asarray(el_deg, float)
    out = np.full(el.size, np.nan)
    ok = np.isfinite(el) & np.isfinite(t)
    if ok.sum() >= 2:
        out[ok] = np.gradient(np.unwrap(np.radians(el[ok])),
                              np.asarray(t, float)[ok]) * 180 / np.pi
    return out


def el_locked(x, el_deg, direction, bin_deg=EL_OFFSET_BIN_DEG):
    """Mean of ``x`` per el bin and sweep direction, at every row.

    Bins of ``bin_deg`` from -180 deg; ``direction`` is +1 or -1 per row.
    A bin with no finite ``x`` contributes 0. Returns ``(per_row,
    {direction: per-bin profile})``.
    """
    x = np.asarray(x, float)
    edges = np.arange(-180, 180 + bin_deg, bin_deg)
    idx = np.clip(np.digitize(el_deg, edges) - 1, 0, len(edges) - 2)
    out = np.zeros_like(x)
    prof = {}
    for s in (-1, 1):
        m = direction == s
        p = np.array([np.nanmean(x[m & (idx == i)])
                      if np.any(m & (idx == i) & np.isfinite(x)) else 0.0
                      for i in range(len(edges) - 1)])
        prof[s] = p
        out[m] = p[idx[m]]
    return out, prof


def el_offset(el_fused_deg, el_deg, t, use=None, bin_deg=EL_OFFSET_BIN_DEG,
              n_blocks=EL_OFFSET_JACKKNIFE_BLOCKS):
    """The raster's elevation offset k * rate + r (v7 block), per row.

    Inputs are the raster's rows in time order; ``use`` (default all)
    selects the rows that enter the fit, and the offset is NaN on the
    others and wherever d or the rate is not finite. Returns ``(offset,
    info)``, ``info`` holding c, k (s) with its formal and block-jackknife
    errors, and the profile and remainder sizes.
    """
    d = wrap180(np.asarray(el_fused_deg, float) - np.asarray(el_deg, float))
    rate = el_rate(el_deg, t)
    ok = np.isfinite(d) & np.isfinite(rate)
    if use is not None:
        ok &= np.asarray(use, bool)
    c = d[ok].mean()
    del0 = d - c
    k, b = np.polyfit(rate[ok], del0[ok], 1)
    del1 = np.where(ok, del0 - k * rate, np.nan)
    direction = np.where(rate < 0, -1, 1)
    locked, prof = el_locked(del1, el_deg, direction, bin_deg)
    remainder = del1 - locked
    offset = np.where(ok, remainder + k * rate, np.nan)
    resid = del0[ok] - (k * rate[ok] + b)
    sxx = np.sum((rate[ok] - rate[ok].mean()) ** 2)
    k_formal = float(np.sqrt(np.sum(resid ** 2) / (ok.sum() - 2) / sxx))
    blocks = np.array_split(np.flatnonzero(ok), n_blocks)
    k_jk = []
    for blk in blocks:
        keep = ok.copy()
        keep[blk] = False
        k_jk.append(np.polyfit(rate[keep], del0[keep], 1)[0])
    k_jk = np.asarray(k_jk)
    k_sigma = float(np.sqrt((len(k_jk) - 1) / len(k_jk)
                            * np.sum((k_jk - k_jk.mean()) ** 2)))
    lag = k * rate[ok]
    return offset, {
        "n_rows": int(ok.sum()),
        "c_deg": float(c),
        "k_s": float(k),
        "k_sigma_s": k_sigma,
        "k_sigma_formal_s": k_formal,
        "k_sigma_method": (f"delete-one-block jackknife over {n_blocks} "
                           "contiguous blocks (the formal error assumes "
                           "uncorrelated residuals; the sway is not)"),
        "lag_rms_deg": float(np.sqrt(np.mean(lag ** 2))),
        "profile_rms_deg": float(np.sqrt(np.mean(locked[ok] ** 2))),
        "remainder_rms_deg": float(np.sqrt(np.mean(remainder[ok] ** 2))),
        "offset_rms_deg": float(np.sqrt(np.mean(offset[ok] ** 2))),
        "profile_bin_deg": bin_deg,
        "profile_deg": {"el_increasing": [round(float(v), 6)
                                          for v in prof[1]],
                        "el_decreasing": [round(float(v), 6)
                                          for v in prof[-1]]},
    }


def _runs(mask):
    """Contiguous [start, stop) index runs where boolean ``mask`` is True."""
    mask = np.asarray(mask, bool)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(edges[::2], edges[1::2]))


def rolling_median(values, valid, half_window):
    """Rolling median of ``values`` over +/- ``half_window`` samples.

    Only ``valid`` entries contribute; positions with no valid neighbour
    return NaN.  Implemented with an explicit loop over a sorted window --
    the arrays here are ~5e4 samples, so clarity beats cleverness.
    """
    values = np.asarray(values, float)
    n = values.size
    out = np.full(n, np.nan)
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return out
    vals = values[idx]
    for i in range(n):
        lo = np.searchsorted(idx, i - half_window, "left")
        hi = np.searchsorted(idx, i + half_window, "right")
        if hi > lo:
            out[i] = np.median(vals[lo:hi])
    return out


def detect_az_slip(motor_az_deg, pot_az_deg, half_window=50, jump_deg=1.0,
                   merge_gap=200):
    """Find discrete motor-azimuth slip / re-home events.

    Slip shows up as a step in ``pot - motor``; a smoothed version of that
    offset is differenced and thresholded.  Returns a boolean per-sample mask
    marking the slip transients themselves.
    """
    offset = wrap180(pot_az_deg - motor_az_deg)
    valid = np.isfinite(offset)
    smooth = rolling_median(offset, valid, half_window)
    jump = np.abs(np.diff(smooth, prepend=smooth[0]))
    mask = np.nan_to_num(jump) > jump_deg
    # Widen each detection so the transient itself is covered, then merge.
    out = mask.copy()
    for s, e in _runs(mask):
        out[max(0, s - merge_gap // 2):min(mask.size, e + merge_gap // 2)] = True
    return out, smooth


def segment_bounds(slip_mask, n):
    """Index boundaries of stable (non-slip) segments."""
    bounds = [0]
    for s, e in _runs(slip_mask):
        bounds.extend([s, e])
    bounds.append(n)
    bounds = sorted(set(np.clip(bounds, 0, n)))
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)
            if bounds[i + 1] > bounds[i]]


def fuse_azimuth(motor_az_steps, pot_az_deg, half_window=56):
    """Complementary-filter azimuth: motor motion anchored to pot level.

    ``half_window`` of 56 samples is +/-30 s at the 0.537 s cadence, which
    cuts the 1.73 deg pot noise to ~0.23 deg.  Slip smeared into that window
    is negligible outside slip episodes and reaches ~1.1 deg at the peak
    episode rate (-133 deg/hr); those samples carry AZ_SLIP_EVENT, and the
    segment-wise offset estimate keeps the episode from contaminating the
    quiet phases either side of it.
    """
    motor_deg = MOTOR_DEG_PER_STEP * np.asarray(motor_az_steps, float)
    pot = np.asarray(pot_az_deg, float)
    n = motor_deg.size

    slip_mask, _ = detect_az_slip(motor_deg, pot)
    have_both = np.isfinite(motor_deg) & np.isfinite(pot)

    offset = np.full(n, np.nan)
    offset_scatter = np.full(n, np.nan)
    raw_offset = wrap180(pot - motor_deg)

    # Estimate the motor->absolute offset independently inside each stable
    # segment so a slip step is never averaged across.
    for s, e in segment_bounds(slip_mask, n):
        seg_valid = have_both[s:e]
        if not seg_valid.any():
            continue
        seg_raw = raw_offset[s:e]
        # Unwrap about the segment median so the rolling median is linear-safe.
        centre = np.median(seg_raw[seg_valid])
        seg_rel = wrap180(seg_raw - centre)
        smooth = rolling_median(seg_rel, seg_valid, half_window)
        offset[s:e] = centre + smooth
        resid = seg_rel - smooth
        # Robust local scatter -> empirical pot noise, per segment.
        good = seg_valid & np.isfinite(resid)
        if good.sum() > 10:
            offset_scatter[s:e] = 1.4826 * np.median(np.abs(resid[good]))

    az = wrap360(motor_deg + offset)

    # Where the motor is absent but the pot is not, fall back to raw pot.
    pot_only = ~np.isfinite(az) & np.isfinite(pot)
    az[pot_only] = wrap360(pot[pot_only])

    flags = np.zeros(n, dtype=np.int32)
    flags[slip_mask] |= FLAG_AZ_SLIP_EVENT
    flags[~np.isfinite(pot)] |= FLAG_AZ_NO_POT

    # Uncertainty: smoothed-pot standard error, floored by the single-sample
    # pot noise where we could not smooth, plus motor quantisation.
    n_eff = np.full(n, np.nan)
    for s, e in segment_bounds(slip_mask, n):
        cnt = np.cumsum(have_both[s:e].astype(float))
        lo = np.maximum(0, np.arange(e - s) - half_window)
        hi = np.minimum(e - s - 1, np.arange(e - s) + half_window)
        n_eff[s:e] = np.maximum(cnt[hi] - np.where(lo > 0, cnt[lo - 1], 0.0), 1.0)
    sigma_pot = np.where(np.isfinite(offset_scatter), offset_scatter, POT_AZ_SIGMA)
    sigma_az = np.sqrt((sigma_pot / np.sqrt(np.nan_to_num(n_eff, nan=1.0))) ** 2
                       + MOTOR_QUANT_SIGMA ** 2 + AZ_FLOOR_SIGMA ** 2)
    sigma_az[pot_only] = np.hypot(POT_AZ_SIGMA, AZ_FLOOR_SIGMA)
    sigma_az[~np.isfinite(az)] = np.nan
    return az, sigma_az, flags, offset


def commanded_azimuth(motor_az_steps, pot_az_deg, times, fused_az_deg):
    """Commanded azimuth: motor motion plus one pot-anchored offset per segment.

    Returns ``az`` (deg, 0-360), ``sigma`` (deg), ``flags`` (AZ_SLEW,
    AZ_POT_DIVERGES, AZ_FUSED_FALLBACK), the per-row ``offset`` (deg, NaN where
    not commanded) and an integer ``segment`` id (-1 where not commanded).
    Rows with no motor, or in a segment with no usable anchor, get the v1
    fused azimuth and AZ_FUSED_FALLBACK.
    """
    motor = MOTOR_DEG_PER_STEP * np.asarray(motor_az_steps, float)
    pot = np.asarray(pot_az_deg, float)
    t = np.asarray(times, float)
    fused = np.asarray(fused_az_deg, float)
    n = motor.size
    az = np.full(n, np.nan)
    sigma = np.full(n, np.nan)
    offset = np.full(n, np.nan)
    segment = np.full(n, -1, dtype=np.int64)
    flags = np.zeros(n, dtype=np.int32)

    rows = np.flatnonzero(np.isfinite(motor) & np.isfinite(t))
    rows = rows[np.argsort(t[rows], kind='stable')]
    next_id = 0
    if rows.size:
        dm = np.abs(np.diff(motor[rows]))
        new_stretch = np.r_[True, (np.diff(t[rows]) > STRETCH_GAP_S) | (dm > REHOME_JUMP_DEG)]
        for s, e in zip(np.flatnonzero(new_stretch), np.r_[np.flatnonzero(new_stretch)[1:], rows.size]):
            sub = rows[s:e]
            m = motor[sub]
            moving = np.r_[False, np.abs(np.diff(m)) > 1e-9]
            # A move is a run of consecutive moving samples; its first row is
            # the sample before the first change (the platform leaves from there).
            starts = np.flatnonzero(moving & ~np.r_[False, moving[:-1]])
            slew = np.zeros(sub.size, bool)
            cuts = [0]
            for a in starts:
                b = a
                while b + 1 < sub.size and moving[b + 1]:
                    b += 1
                lo = a - 1
                if np.ptp(m[lo:b + 1]) > BIG_SLEW_DEG:
                    slew[lo:b + 1] = True
                    cuts.append(lo)
            cuts = sorted(set(cuts)) + [sub.size]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                seg = sub[c0:c1]
                if seg.size == 0:
                    continue
                quiet = ~slew[c0:c1]
                raw = wrap180(pot[seg] - motor[seg])
                usable = quiet & np.isfinite(raw)
                if usable.any():
                    t_first = t[seg][usable][0]
                    window = usable & (t[seg] <= t_first + ANCHOR_WINDOW_S)
                    if window.sum() < ANCHOR_MIN_SAMPLES:
                        window = usable
                else:
                    window = usable
                if window.sum() < ANCHOR_MIN_SAMPLES:
                    continue
                centre = np.median(raw[window])
                rel = wrap180(raw[window] - centre)
                value = centre + np.median(rel)
                scatter = 1.4826 * np.median(np.abs(rel - np.median(rel)))
                offset[seg] = value
                segment[seg] = next_id
                next_id += 1
                az[seg] = wrap360(motor[seg] + value)
                sigma[seg] = np.sqrt((scatter / np.sqrt(window.sum())) ** 2
                                     + MOTOR_QUANT_SIGMA ** 2 + AZ_FLOOR_SIGMA ** 2)
                flags[seg[slew[c0:c1]]] |= FLAG_AZ_SLEW

    fallback = ~np.isfinite(az)
    az[fallback] = fused[fallback]
    flags[fallback & np.isfinite(fused)] |= FLAG_AZ_FUSED_FALLBACK
    diverges = (~fallback & np.isfinite(pot)
                & (np.abs(wrap180(pot - az)) > AZ_DIVERGE_DEG))
    flags[diverges] |= FLAG_AZ_POT_DIVERGES
    return az, sigma, flags, offset, segment


def detect_el_stuck(imu_el_deg, motor_el_steps, window=200, imu_ptp_deg=3.0,
                    motor_ptp_deg=30.0):
    """Flag samples where the EL motor commands motion the antenna refuses.

    The failure signature is unambiguous: the motor count sweeps a large
    range while the gravity-referenced IMU elevation stays put.
    """
    imu = np.asarray(imu_el_deg, float)
    motor = MOTOR_DEG_PER_STEP * np.asarray(motor_el_steps, float)
    n = imu.size
    stuck = np.zeros(n, bool)
    unwrapped = np.full(n, np.nan)
    ok = np.isfinite(imu)
    if ok.any():
        unwrapped[ok] = np.rad2deg(np.unwrap(np.deg2rad(imu[ok])))
    for i in range(0, n, 10):
        lo, hi = max(0, i - window), min(n, i + window)
        seg_i = unwrapped[lo:hi]
        seg_m = motor[lo:hi]
        gi, gm = np.isfinite(seg_i), np.isfinite(seg_m)
        if gi.sum() < 20 or gm.sum() < 20:
            continue
        if np.ptp(seg_i[gi]) < imu_ptp_deg and np.ptp(seg_m[gm]) > motor_ptp_deg:
            stuck[lo:hi] = True
    return stuck


def detect_az_slip_ramp(az_deg, motor_az_steps, times,
                        half_s=SLIP_RAMP_HALF_S,
                        thresh_deg_per_hr=SLIP_RAMP_DEG_PER_HR,
                        gap_s=5.0):
    """Flag sustained azimuth slip -- the platform losing ground to the motor.

    Measures the rate of change of (fused azimuth - motor azimuth) over a
    +/-``half_s`` window and thresholds it.  Complements
    :func:`detect_az_slip`, which sees steps but not ramps.

    Operates per contiguous time segment so a data gap is never differenced
    across, and shrinks the window at segment edges so a transient in the
    first minute is still visible -- the 07-17 startup transient sits
    entirely inside one window half-width of the scan start.
    """
    az = np.asarray(az_deg, float)
    motor = MOTOR_DEG_PER_STEP * np.asarray(motor_az_steps, float)
    times = np.asarray(times, float)
    n = az.size
    out = np.zeros(n, bool)

    ok = np.isfinite(az) & np.isfinite(motor)
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)
    # Split into contiguous runs; unwrapping across a gap is meaningless.
    breaks = np.flatnonzero(np.diff(times[idx]) > gap_s)
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks + 1, [idx.size]))

    for s, e in zip(starts, stops):
        sub = idx[s:e]
        if sub.size < 20:
            continue
        t_sub = times[sub]
        div = (np.rad2deg(np.unwrap(np.deg2rad(az[sub])))
               - np.rad2deg(np.unwrap(np.deg2rad(motor[sub]))))
        # Window edges by time, clipped to the segment -- this is what keeps
        # the detector alive within half_s of a segment boundary.
        lo = np.searchsorted(t_sub, t_sub - half_s, "left")
        hi = np.searchsorted(t_sub, t_sub + half_s, "right") - 1
        dt_win = t_sub[hi] - t_sub[lo]
        valid = dt_win > max(half_s * 0.5, 1.0)
        rate = np.zeros(sub.size)
        rate[valid] = ((div[hi[valid]] - div[lo[valid]])
                       / (dt_win[valid] / 3600.0))
        out[sub[valid & (np.abs(rate) > thresh_deg_per_hr)]] = True
    return out


def detect_el_solution_glitch(el_deg, times, file_index,
                              thresh_deg_per_s=EL_SLEW_MAX_DEG_S,
                              dt_min=EL_SLEW_DT_MIN_S, dt_max=EL_SLEW_DT_MAX_S):
    """Flag samples adjacent to an unphysical elevation slew.

    For each pair of temporally adjacent samples (i, i+1) in the same file
    with ``dt_min < dt < dt_max`` and both elevations finite, computes
    ``|el[i+1] - el[i]| / dt`` and flags **both** i and i+1 if it exceeds
    ``thresh_deg_per_s`` -- the transition identifies a bad pair; which
    member is the bad one is not determined by the rate alone. The
    difference is wrapped into +/-180 deg (v3), so a pass through nadir
    (el +180 -> -180) is not a slew; unwrapped, those passes fired the flag
    on 126 rows of v2.0 (memo 003).

    Reference implementation: beam-analyst's
    ``notebooks/arp/marjum-2026-07/detect_el_slew_glitch.py``, which this
    reproduces exactly (verified against ``disc_mask.npy``, 604/604 agree
    over the 07-17/18 beam-scan window). Do not substitute a "differs from
    both neighbours" test: it misses glitch runs of 2-3 consecutive samples
    and only partially heals the affected elevation bands.
    """
    el = np.asarray(el_deg, float)
    t = np.asarray(times, float)
    fi = np.asarray(file_index)
    n = el.size

    same_file = fi[1:] == fi[:-1]
    dt = np.diff(t)
    d_el = np.abs(wrap180(np.diff(el)))
    testable = (same_file & np.isfinite(d_el) & np.isfinite(dt)
                & (dt > dt_min) & (dt < dt_max))

    bad = np.zeros(n - 1, bool)
    bad[testable] = (d_el[testable] / dt[testable]) > thresh_deg_per_s

    out = np.zeros(n, bool)
    out[:-1] |= bad
    out[1:] |= bad
    return out


def detect_el_motion(imu_el_deg, window=100, ptp_deg=3.0):
    """Per-sample mask of genuine (IMU-observed) elevation motion."""
    imu = np.asarray(imu_el_deg, float)
    n = imu.size
    ok = np.isfinite(imu)
    unwrapped = np.full(n, np.nan)
    if ok.any():
        unwrapped[ok] = np.rad2deg(np.unwrap(np.deg2rad(imu[ok])))
    out = np.zeros(n, bool)
    for i in range(n):
        lo = max(0, i - window)
        seg = unwrapped[lo:i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 10 and np.ptp(seg) > ptp_deg:
            out[i] = True
    return out


def detect_uncommanded(imu_el_deg, motor_el_steps, window=200,
                       imu_ptp_deg=20.0, motor_ptp_deg=1.0):
    """Flag antenna motion with no corresponding motor command."""
    imu = np.asarray(imu_el_deg, float)
    motor = MOTOR_DEG_PER_STEP * np.asarray(motor_el_steps, float)
    n = imu.size
    out = np.zeros(n, bool)
    unwrapped = np.full(n, np.nan)
    ok = np.isfinite(imu)
    if ok.any():
        unwrapped[ok] = np.rad2deg(np.unwrap(np.deg2rad(imu[ok])))
    for i in range(0, n, 10):
        lo, hi = max(0, i - window), min(n, i + window)
        seg_i, seg_m = unwrapped[lo:hi], motor[lo:hi]
        gi, gm = np.isfinite(seg_i), np.isfinite(seg_m)
        if gi.sum() < 20 or gm.sum() < 20:
            continue
        if np.ptp(seg_i[gi]) > imu_ptp_deg and np.ptp(seg_m[gm]) < motor_ptp_deg:
            out[lo:hi] = True
    return out


def fuse_elevation(imu_el_deg, motor_el_steps, uncommanded_el_deg=None):
    """Elevation from the IMU, with a flagged motor-only fallback.

    ``uncommanded_el_deg`` (v6) is the elevation ``detect_uncommanded``
    runs on: the table passes the accelerometer el where the firmware el
    exists (NaN elsewhere, never the motor fallback). Unwrapping the
    firmware mean's wrap glitches near +/-180 deg spans 360-1800 deg in a
    window and set UNCOMMANDED_MOTION on parks and commanded slews. The
    default (None) runs it on ``imu_el_deg``, as v5 did.
    """
    imu = np.asarray(imu_el_deg, float)
    motor_deg = wrap180(MOTOR_DEG_PER_STEP * np.asarray(motor_el_steps, float))
    n = imu.size

    el = np.where(np.isfinite(imu), wrap180(imu), np.nan)
    sigma = np.full(n, np.nan)
    sigma[np.isfinite(el)] = IMU_EL_SIGMA
    flags = np.zeros(n, dtype=np.int32)

    stuck = detect_el_stuck(imu, motor_el_steps)
    flags[stuck] |= FLAG_EL_STUCK
    el_unc = imu if uncommanded_el_deg is None else uncommanded_el_deg
    flags[detect_uncommanded(el_unc, motor_el_steps)] |= FLAG_UNCOMMANDED

    # Once the EL drive has demonstrably failed, every later sample is
    # parked-or-suspect: mark the whole tail so no consumer fits through it.
    # The stall detector uses a +/-window, so its first trigger can precede
    # the last genuine motion; start the tail at the later of the two so the
    # flag never contradicts an observed rotation.
    if stuck.any():
        first_stuck = int(np.flatnonzero(stuck)[0])
        moving = detect_el_motion(imu)
        prior = np.flatnonzero(moving[:min(n, first_stuck + 2 * 200)])
        start = max(first_stuck, int(prior[-1]) + 1) if prior.size else first_stuck
        flags[start:] |= FLAG_EL_POST_FAILURE

    # IMU-less samples: motor only, and with no way to validate it.
    fallback = ~np.isfinite(el) & np.isfinite(motor_deg)
    el[fallback] = motor_deg[fallback]
    flags[~np.isfinite(imu)] |= FLAG_EL_NO_IMU
    # Unvalidated motor elevation: quote the observed motor-vs-IMU spread.
    sigma[fallback] = np.nan  # filled by caller from the measured disagreement
    return el, sigma, flags


def lidar_height(distance_m, imu_el_deg, el_lo=70.0, el_hi=95.0):
    """Ground-return height estimates from the platform LIDAR.

    Returns a masked array of plausible heights: sentinel and structure-hit
    returns removed, restricted to feed-down orientations.
    """
    d = np.asarray(distance_m, float)
    el = np.asarray(imu_el_deg, float)
    good = (np.isfinite(d) & (d != LIDAR_SENTINEL)
            & (d > LIDAR_MIN_VALID) & (d < LIDAR_MAX_VALID)
            & np.isfinite(el) & (np.abs(el) >= el_lo) & (np.abs(el) <= el_hi))
    out = np.full(d.size, np.nan)
    out[good] = d[good]
    return out
