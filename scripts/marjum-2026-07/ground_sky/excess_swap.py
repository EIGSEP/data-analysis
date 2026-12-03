"""Which change removed the raster's low-frequency ground excess? One variable at a time.

Builds ``derived/ground_sky/excess_swap_vNNNN``. On beam ``empirical_raster_v0013``
(right-handed pointing v4, no axle tilt) the flagged 07-17 raster's ground term
was ~3600 GSM K at 64 MHz; on ``empirical_raster_v0017`` (left-handed pointing v5,
a +4.74 deg along-axle tilt, el offset 0.05 instead of 0.93 deg) it is ~300 K
(``raster_sky_v0006`` and ``v0007``, memo 008). Four things changed together:

- **beam**: the fitted beam pattern (v0013 or v0017's ``empirical_beam.npz``);
- **hand**: the azimuth handedness, pointing v4 with v0013's az offset, or v5
  with v0017's;
- **tilt**: the along-axle tilt, 0 or v0017's;
- **el**: the el-zero offset, v0013's or v0017's.

All 16 combinations are fitted with ``raster_sky.py``'s base model (GSM through
the beam, one ground column, a constant, the transmitter's leakage, the Sun and
a drift; no Y_lm, no reflection), on the same rows, flags and frequencies, so
only the four choices differ. T_gnd is the ground coefficient over the GSM
coefficient, in GSM kelvin, with a jackknife over ``--block-s`` blocks (and,
from v0002, over each of ``--jk-blocks``) and the formal error (independent
rows). Both coefficients are recorded: the GSM coefficient is the receiver's
gain and the ground coefficient the gain times the ground's brightness, so a
physical fit has both positive.

For the present geometry (all four from v0017), v0002 also records the
residual's diagnostics: its rms and row-to-row scatter against the radiometer
equation, its autocorrelation, and its correlation between frequencies (row
by row, in 10 s means, and row-to-row differences).

The pointing is table v5, which this script reads by version; v4's azimuth is
v5's negated, and every other column is the same (``curation/README.md``,
2026-10-28), so v4 is rebuilt here as ``-az_deg`` on the same rows. The
campaign's table is v6 since 2026-11-06 (it changes ``el_deg`` on some rows
and the quality rules), so point ``EIGSEP_CAMPAIGN_ROOT`` at a campaign whose
``curation/pointing_table.*`` are v5's (``marjum-2026-07`` at commit
``d50519c``); the loader refuses any other version, and the table's SHA-256
is recorded.

Run::

    export EIGSEP_CAMPAIGN_ROOT=/path/to/marjum-2026-07
    python excess_swap.py v0002
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time

import eigsep_data
import eigsep_sim
from eigsep_base.const import MARJUM_PASS
from eigsep_data import MetadataIndex
from eigsep_sim.design_matrix import HealpixBeam, HorizonProfile, build_design_matrix
from eigsep_sim.observer import EarthSurface

import sun as sunmod
from common import (
    CHANNEL_MHZ, HERE, HORIZON_PROFILES, beam_rotation, campaign_root, git_rev, rows_at_height, sha256,
)
from fit_ground_sky import gsm_maps

OLD, NEW = "derived/beam/empirical_raster_v0013", "derived/beam/empirical_raster_v0017"
POINTINGS = {OLD: "v4", NEW: "v5"}


def geometry(product, campaign):
    """az_add / el_add / tilt / psi of a beam product's fit (``common.beam_geometry``
    for any product)."""
    from eigsep_data.beam_mapping.tx_fit import PARAM_NAMES

    with np.load(campaign / product / "dpss/diagnostics.npz") as d:
        vals = np.asarray(d["params"], float)
        p = dict(zip(PARAM_NAMES, np.pad(vals, (0, len(PARAM_NAMES) - vals.size))))
        return {"az_add_deg": float(d["az_offset_deg"] + p["az_zero_delta_deg"]),
                "el_add_deg": float(p["el_zero_delta_deg"]),
                "axle_tilt_deg": float(p["axle_tilt_delta_deg"]), "psi_deg": float(d["psi_deg"])}


def jackknife(A, y, blk):
    """Delete-one-block jackknife error of the ground/GSM coefficient ratio."""
    v = []
    for bb in np.unique(blk):
        s = blk != bb
        c, *_ = np.linalg.lstsq(A[s], y[s], rcond=None)
        v.append(c[1] / c[0])
    v = np.array(v)
    n = len(v)
    return float(np.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2)))


def residual_diagnostics(R, t, freqs, smooth_s=10.0):
    """The fractional residual (nfreq, nrow; NaN where flagged) against the radiometer
    equation for the six averaged channels, its autocorrelation, and its correlation
    between frequencies."""
    tau = float(np.median(np.diff(t)))
    rad = 1 / np.sqrt(6 * CHANNEL_MHZ * 1e6 * tau)
    adjacent = np.diff(t) < 2 * tau
    nsm = max(1, int(round(smooth_s / tau)))

    def smooth(r):
        k = np.ones(nsm)
        w = np.isfinite(r).astype(float)
        num, den = np.convolve(np.where(np.isfinite(r), r, 0), k, "same"), np.convolve(w, k, "same")
        return np.where(den >= nsm / 2, num / np.maximum(den, 1), np.nan)

    per = []
    lags_s = (0.5, 1, 2.5, 5, 10, 30, 60)
    for i, f in enumerate(freqs):
        r = R[i]
        d = np.diff(r)[adjacent] / np.sqrt(2)
        d = d[np.isfinite(d)]
        mad = 1.4826 * np.median(np.abs(d - np.median(d)))
        # autocorrelation over all row pairs at each lag (rows are uniform in time; flagged rows skipped)
        rr = r - np.nanmean(r)
        acf = {}
        for L in lags_s:
            k = max(1, int(round(L / tau)))
            a, b_ = rr[:-k], rr[k:]
            ok = np.isfinite(a) & np.isfinite(b_)
            acf[f"{L:g}"] = float(np.sum(a[ok] * b_[ok]) / np.sqrt(np.sum(a[ok] ** 2) * np.sum(b_[ok] ** 2)))
        per.append({"freq_mhz": float(f), "n_rows": int(np.isfinite(r).sum()),
                    "rms_frac": float(np.nanstd(r)), "row_diff_rms_frac": float(d.std()),
                    "row_diff_mad_frac": float(mad), "row_diff_tail_frac": float(np.mean(np.abs(d) > 5 * mad)),
                    "acf": acf})

    def corr(M):
        ok = np.all(np.isfinite(M), 0)
        return np.corrcoef(M[:, ok]).tolist(), int(ok.sum())

    c_row, n_row = corr(R)
    c_sm, n_sm = corr(np.array([smooth(r) for r in R]))
    c_d, n_d = corr(np.where(adjacent, np.diff(R, axis=1), np.nan))
    return {"tau_s": tau, "radiometer_frac": float(rad), "channels": 6, "smooth_s": smooth_s,
            "per_freq": per, "corr_rows": c_row, "corr_rows_n": n_row, "corr_smoothed": c_sm,
            "corr_smoothed_n": n_sm, "corr_row_diff": c_d, "corr_row_diff_n": n_d}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("version")
    ap.add_argument("--start", default="2026-07-17T20:26:00Z")
    ap.add_argument("--stop", default="2026-07-17T21:28:40Z")
    ap.add_argument("--era", default="91m")
    ap.add_argument("--freqs", type=float, nargs="+", default=[64.5, 70.0, 75.0, 82.0, 125.0, 140.0, 162.0])
    ap.add_argument("--nside", type=int, default=8)
    ap.add_argument("--block-s", type=float, default=120.0)
    ap.add_argument("--jk-blocks", type=float, nargs="+", default=[10.0, 30.0, 120.0, 600.0])
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()

    campaign = campaign_root()
    out_dir = args.out_dir or campaign / "derived/ground_sky" / f"excess_swap_{args.version}"
    if (out_dir / "excess_swap.json").exists():
        sys.exit("exists; versions are immutable")
    a, b = pd.Timestamp(args.start).timestamp(), pd.Timestamp(args.stop).timestamp()
    B = MetadataIndex(campaign / "data").select(time=(a, b)).load_bundle(
        antenna="box-air", products=["flags@v3", "pointing@v5"])
    f = B.freqs_mhz
    ch = np.rint(f / CHANNEL_MHZ).astype(int)
    D = B.data.astype(float)
    D[((B.flags.astype(np.uint16) & ~np.uint16((1 << 9) | (1 << 10))) != 0) | (D <= 0)] = np.nan
    p = B.pointing
    ok = ((B.meta.rfswitch == "RFANT").to_numpy() & p.quality.isin(["ok", "suspect"]).to_numpy()
          & np.isfinite(p.az_deg.to_numpy()) & np.isfinite(p.el_deg.to_numpy()))
    at_height, era_counts = rows_at_height(B.meta.file.to_numpy(), args.era, campaign)
    ok &= at_height
    t = B.t[ok]
    az5, el = p.az_deg.to_numpy()[ok], p.el_deg.to_numpy()[ok]
    pt = {"v5": (az5, el), "v4": (-az5, el)}
    print(f"{len(t)} rows at {args.era}", flush=True)

    beams = {k: HealpixBeam.from_npz(campaign / k / "dpss/empirical_beam.npz") for k in (OLD, NEW)}
    geoms = {k: geometry(k, campaign) for k in (OLD, NEW)}
    # the same beam slices in both: the nearest usable slice of the new beam to each target
    bf = beams[NEW].freqs_hz / 1e6
    idx = []
    for x in args.freqs:
        cand = [i for i in range(len(bf)) if beams[NEW].meta["empirical_frequency_mask"][i]
                and beams[OLD].meta["empirical_frequency_mask"][i]]
        idx.append(min(cand, key=lambda i: abs(bf[i] - x)))
    assert np.allclose(beams[OLD].freqs_hz[idx], beams[NEW].freqs_hz[idx])
    freqs = bf[idx]
    beams = {k: v.select(idx) for k, v in beams.items()}
    Y = np.array([np.nanmean(D[:, np.isin(np.abs(ch - int(round(x / CHANNEL_MHZ))), [3, 4, 5])], axis=1)
                  for x in freqs])[:, ok]
    lat, lon, hgt = MARJUM_PASS
    rg = EarthSurface(lat, lon, hgt).rot_gal2top_stack(Time(t, format="unix")).astype(float)
    hz = sunmod.true_horizon(HorizonProfile.from_npz(campaign / f"{HORIZON_PROFILES}.npz", args.era))
    gsm = gsm_maps(freqs, args.nside)
    geom = sunmod.sun_geometry(t, args.era)
    tx = sunmod.transmitter_enu()
    v = tx - sunmod.antenna_enu(args.era)
    gm = np.radians(sunmod.grid_to_true_deg())
    v = np.array([[np.cos(gm), -np.sin(gm), 0], [np.sin(gm), np.cos(gm), 0], [0, 0, 1]]) @ (v / np.linalg.norm(v))
    tt = (t - t.mean()) / 3600
    blk = ((t - t.min()) // args.block_s).astype(int)

    res = []
    R = np.full(Y.shape, np.nan)        # fractional residual of the present geometry's fits
    for bk, hk, tk, ek in itertools.product((OLD, NEW), repeat=4):
        g = {"az_add_deg": geoms[hk]["az_add_deg"], "el_add_deg": geoms[ek]["el_add_deg"],
             "axle_tilt_deg": geoms[tk]["axle_tilt_deg"], "psi_deg": geoms[NEW]["psi_deg"]}
        az, el = pt[POINTINGS[hk]]
        rb = beam_rotation(az, el, geometry=g)
        beam = beams[bk]
        dm = build_design_matrix(beam, [hz], rg, rb, args.nside, offset_groups=False, nside_int=64)
        colG = np.einsum("ftp,fp->ft", dm.A[:, :, dm.sky], gsm)
        colN = dm.A[:, :, dm.ground][:, :, 0]
        colS = sunmod.sun_column(beam, rb, geom, "knife")
        colT = beam(np.einsum("tji,j->it", rb, v))
        tag = {"beam": bk[-5:], "hand": POINTINGS[hk], "tilt": tk[-5:], "el": ek[-5:]}
        rows = []
        for i, x in enumerate(freqs):
            y = Y[i]
            m = np.isfinite(y)
            A = np.stack([colG[i], colN[i], np.ones_like(y), colT[i], colS[i], tt], 1)
            co, *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
            resid = y[m] - A[m] @ co
            cov = np.linalg.inv(A[m].T @ A[m]) * np.mean(resid ** 2)
            J = np.zeros(A.shape[1])
            J[0], J[1] = -co[1] / co[0] ** 2, 1 / co[0]
            rms = float(np.sqrt(np.mean(resid ** 2)) / np.mean(y[m]))
            rows.append({"freq_mhz": float(x), "n_rows": int(m.sum()), "T_gnd_gsm_k": float(co[1] / co[0]),
                         "sigma_T_gnd_gsm_k": jackknife(A[m], y[m], blk[m]),
                         "sigma_T_gnd_formal_k": float(np.sqrt(J @ cov @ J)),
                         "sigma_T_gnd_jk_by_block_k": {f"{b:g}": jackknife(
                             A[m], y[m], ((t[m] - t.min()) // b).astype(int)) for b in args.jk_blocks},
                         "gsm_coef": float(co[0]), "sigma_gsm_coef": float(np.sqrt(cov[0, 0])),
                         "ground_coef": float(co[1]), "sigma_ground_coef": float(np.sqrt(cov[1, 1])),
                         "rms_frac": rms, "f_gnd_range": [float(colN[i][m].min()), float(colN[i][m].max())]})
            if bk == hk == tk == ek == NEW:
                R[i, m] = resid / np.mean(y[m])
        res.append({**tag, "geometry": g, "results": rows})
        print(" ".join(f"{k}={v_}" for k, v_ in tag.items()) + "  "
              + "  ".join(f"{r['freq_mhz']:.0f}:{r['T_gnd_gsm_k']:.0f}±{r['sigma_T_gnd_gsm_k']:.0f}"
                          f"/{r['sigma_T_gnd_formal_k']:.0f} (gsm {r['gsm_coef']:+.0f})" for r in rows), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "excess_swap.json").write_text(json.dumps({
        "provenance": {
            "product": "ground_sky_excess_swap", "version": args.version,
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": "data-analysis/scripts/marjum-2026-07/ground_sky/excess_swap.py",
            "argv": sys.argv[1:],
            "code": {"data-analysis": git_rev(HERE), "eigsep_data": git_rev(eigsep_data.__path__[0]),
                     "eigsep_sim": git_rev(Path(eigsep_sim.__file__).parent)},
            "inputs": {**{k: sha256(campaign / k / "dpss/empirical_beam.npz") for k in (OLD, NEW)},
                       "curation/pointing_table.parquet": sha256(campaign / "curation/pointing_table.parquet")},
            "height": {"era": args.era, "rows": len(t), "mode_table_eras": era_counts}},
        "params": {k: v_ for k, v_ in vars(args).items() if k not in ("version", "out_dir")},
        "geometries": {k[-5:]: g for k, g in geoms.items()},
        "residuals_present": residual_diagnostics(R, t, freqs),
        "results": res}, indent=1))


if __name__ == "__main__":
    main()
