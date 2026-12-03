"""What does the flag mask select in the raster, and does the ground term depend on it?

Builds ``derived/ground_sky/raster_mask_vNNNN``. ``flags@v3`` bit 7
(``unsupported_background``) is not an RFI detection: ``eigsep_data.rfi_supported``
sets it where its smooth background (DPSS, ~1000 s in time) is too poorly
constrained to test against, which on a rotating antenna is wherever the power
moves fast. Its RFI detectors (bits 2-6) run only where the background is
supported, so bit-7 cells are untested, not clean.

The 07-17 raster's base regression (as ``excess_swap.py``: GSM through the beam,
one ground column, a constant, the transmitter's leakage, the Sun and a drift)
is fitted on the same rows and frequencies under three masks:

- ``default``: any ``flags@v3`` bit except 9 (what memo 008 uses);
- ``no_bit7``: bits 1-6, grown by one row either side (bit 8, the flagger's
  guard, is dropped because it also grows around bit 7);
- ``none``: only nonpositive or invalid samples (bit 1).

Each is fitted by least squares and robustly: iterate, dropping rows whose
residual is more than ``--clip`` robust sigmas (1.4826 MAD) from the median,
until the kept set stops changing. The jackknife deletes 120 s blocks and refits
on the kept rows without re-clipping. Two geometries: the present one (beam
``empirical_raster_v0017``, left-handed pointing v5) and the previous one
(``empirical_raster_v0013``, right-handed v4).

Also recorded, for the present geometry at 64-82 MHz: the fraction of
otherwise clean rows (bits 1-6) that bit 7 removes, by ground-fraction quintile
and by 5-min block; and the robust ``no_bit7`` fit on the halves before and
after ``--split``.

As ``excess_swap.py``, the pointing must be table v5: point
``EIGSEP_CAMPAIGN_ROOT`` at a campaign whose ``curation/pointing_table.*`` are
v5's.

Run::

    export EIGSEP_CAMPAIGN_ROOT=/path/to/marjum-2026-07
    python raster_mask.py v0001
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time
from scipy.ndimage import binary_dilation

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
from excess_swap import NEW, OLD, POINTINGS, geometry, jackknife
from fit_ground_sky import gsm_maps


def fit(A, y, clip=None, max_iter=50):
    """Least squares of y on A over finite rows; with ``clip``, iteratively drop rows
    more than ``clip`` robust sigmas from the median residual. Returns the
    coefficients and the kept-row mask."""
    m = np.isfinite(y)
    fin = m.copy()
    for _ in range(max_iter if clip else 1):
        co, *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
        if not clip:
            break
        r = y - A @ co
        med = np.median(r[m])
        s = 1.4826 * np.median(np.abs(r[m] - med))
        m2 = fin & (np.abs(r - med) < clip * s)
        if (m2 == m).all():
            break
        m = m2
    return co, m


def summarize(A, y, co, m, blk):
    resid = y[m] - A[m] @ co
    return {"n_rows": int(np.isfinite(y).sum()), "n_kept": int(m.sum()),
            "T_gnd_gsm_k": float(co[1] / co[0]), "sigma_T_gnd_gsm_k": jackknife(A[m], y[m], blk[m]),
            "gsm_coef": float(co[0]), "ground_coef": float(co[1]),
            "rms_frac": float(np.sqrt(np.mean(resid ** 2)) / np.mean(y[m]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("version")
    ap.add_argument("--start", default="2026-07-17T20:26:00Z")
    ap.add_argument("--stop", default="2026-07-17T21:28:40Z")
    ap.add_argument("--split", default="2026-07-17T21:06:00Z")
    ap.add_argument("--era", default="91m")
    ap.add_argument("--freqs", type=float, nargs="+", default=[64.5, 70.0, 75.0, 82.0, 125.0, 140.0, 162.0])
    ap.add_argument("--nside", type=int, default=8)
    ap.add_argument("--block-s", type=float, default=120.0)
    ap.add_argument("--clip", type=float, default=4.0)
    ap.add_argument("--clip-alt", type=float, nargs="+", default=[3.0, 6.0])
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()

    campaign = campaign_root()
    out_dir = args.out_dir or campaign / "derived/ground_sky" / f"raster_mask_{args.version}"
    if (out_dir / "raster_mask.json").exists():
        sys.exit("exists; versions are immutable")
    a, b = pd.Timestamp(args.start).timestamp(), pd.Timestamp(args.stop).timestamp()
    B = MetadataIndex(campaign / "data").select(time=(a, b)).load_bundle(
        antenna="box-air", products=["flags@v3", "pointing@v5"])
    f = B.freqs_mhz
    ch = np.rint(f / CHANNEL_MHZ).astype(int)
    D0 = B.data.astype(float)
    F = B.flags.astype(np.uint16)
    bit = lambda k: ((F >> k) & 1).astype(bool)  # noqa: E731
    nonpos = D0 <= 0
    rfi = np.zeros(F.shape, bool)
    for k in range(1, 7):
        rfi |= bit(k)
    masks = {"default": ((F & ~np.uint16(1 << 9)) != 0) | nonpos,
             "no_bit7": binary_dilation(rfi, np.ones((3, 1), bool)) | nonpos,
             "none": bit(1) | nonpos}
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
    bf = beams[NEW].freqs_hz / 1e6
    cand = [i for i in range(len(bf)) if beams[NEW].meta["empirical_frequency_mask"][i]
            and beams[OLD].meta["empirical_frequency_mask"][i]]
    idx = [min(cand, key=lambda i: abs(bf[i] - x)) for x in args.freqs]
    freqs = bf[idx]
    beams = {k: v.select(idx) for k, v in beams.items()}
    sel = [np.isin(np.abs(ch - int(round(x / CHANNEL_MHZ))), [3, 4, 5]) for x in freqs]
    Y = {name: np.array([np.nanmean(np.where(mk, np.nan, D0)[:, s], axis=1) for s in sel])[:, ok]
         for name, mk in masks.items()}
    # the samples bit 7 alone removes, and whether the flagger tested them at all
    low = np.logical_or.reduce([s for s, x in zip(sel, freqs) if x < 90])
    added = (masks["default"] & ~masks["no_bit7"])[ok][:, low]
    untested = bit(7)[ok][:, low]

    lat, lon, hgt = MARJUM_PASS
    rg = EarthSurface(lat, lon, hgt).rot_gal2top_stack(Time(t, format="unix")).astype(float)
    hz = sunmod.true_horizon(HorizonProfile.from_npz(campaign / f"{HORIZON_PROFILES}.npz", args.era))
    gsm = gsm_maps(freqs, args.nside)
    geom = sunmod.sun_geometry(t, args.era)
    v = sunmod.transmitter_enu() - sunmod.antenna_enu(args.era)
    gm = np.radians(sunmod.grid_to_true_deg())
    v = np.array([[np.cos(gm), -np.sin(gm), 0], [np.sin(gm), np.cos(gm), 0], [0, 0, 1]]) @ (v / np.linalg.norm(v))
    tt = (t - t.mean()) / 3600
    blk = ((t - t.min()) // args.block_s).astype(int)
    early = t < pd.Timestamp(args.split).timestamp()

    res = {}
    selection = {}
    for label, k in (("present", NEW), ("previous", OLD)):
        g = geoms[k]
        rb = beam_rotation(*pt[POINTINGS[k]], geometry=g)
        dm = build_design_matrix(beams[k], [hz], rg, rb, args.nside, offset_groups=False, nside_int=64)
        colG = np.einsum("ftp,fp->ft", dm.A[:, :, dm.sky], gsm)
        colN = dm.A[:, :, dm.ground][:, :, 0]
        colS = sunmod.sun_column(beams[k], rb, geom, "knife")
        colT = beams[k](np.einsum("tji,j->it", rb, v))
        rows = []
        for i, x in enumerate(freqs):
            A = np.stack([colG[i], colN[i], np.ones(len(t)), colT[i], colS[i], tt], 1)
            r = {"freq_mhz": float(x)}
            for name in masks:
                y = Y[name][i]
                co, m = fit(A, y)
                r[name] = summarize(A, y, co, m, blk)
                co, m = fit(A, y, args.clip)
                r[f"{name}_robust"] = summarize(A, y, co, m, blk)
            for c in args.clip_alt:
                co, m = fit(A, Y["no_bit7"][i], c)
                r[f"no_bit7_robust_clip{c:g}"] = summarize(A, Y["no_bit7"][i], co, m, blk)
            if label == "present":
                for half, s in (("before_split", early), ("after_split", ~early)):
                    y = np.where(s, Y["no_bit7"][i], np.nan)
                    co, m = fit(A, y, args.clip)
                    r[f"no_bit7_robust_{half}"] = summarize(A, y, co, m, blk)
            rows.append(r)
            print(f"{label} {x:6.1f}  " + "  ".join(
                f"{n}:{r[n]['T_gnd_gsm_k']:.0f}±{r[n]['sigma_T_gnd_gsm_k']:.0f}({'+' if r[n]['gsm_coef'] > 0 else '-'})"
                for n in ("default", "no_bit7_robust", "none_robust")), flush=True)
        res[label] = {"geometry": g, "beam": k[-5:], "pointing": POINTINGS[k], "results": rows}
        if label == "present":
            # what bit 7 selects: rows clean in bits 1-6 at 64-82 MHz, kept or not by the default mask
            for i, x in enumerate(freqs):
                if x > 90:
                    continue
                clean = np.isfinite(Y["no_bit7"][i])
                kept = np.isfinite(Y["default"][i])
                fg = colN[i]
                q = np.quantile(fg[clean], np.linspace(0, 1, 6))
                quint = [{"f_gnd": [float(lo), float(hi)],
                          "kept_frac": float(kept[clean & (fg >= lo) & (fg <= hi)].mean()),
                          "n": int((clean & (fg >= lo) & (fg <= hi)).sum())} for lo, hi in zip(q[:-1], q[1:])]
                blocks = []
                for s0 in np.arange(t.min(), t.max(), 300.0):
                    s = clean & (t >= s0) & (t < s0 + 300)
                    if s.any():
                        blocks.append({"start_utc": pd.Timestamp(s0, unit="s").isoformat(),
                                       "n_clean": int(s.sum()), "kept_frac": float(kept[s].mean())})
                selection[f"{x:.3f}"] = {"by_f_gnd_quintile": quint, "by_5min": blocks,
                                         "kept_frac": float(kept[clean].mean()), "n_clean": int(clean.sum())}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raster_mask.json").write_text(json.dumps({
        "provenance": {
            "product": "ground_sky_raster_mask", "version": args.version,
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": "data-analysis/scripts/marjum-2026-07/ground_sky/raster_mask.py",
            "argv": sys.argv[1:],
            "code": {"data-analysis": git_rev(HERE), "eigsep_data": git_rev(eigsep_data.__path__[0]),
                     "eigsep_sim": git_rev(Path(eigsep_sim.__file__).parent)},
            "inputs": {**{k: sha256(campaign / k / "dpss/empirical_beam.npz") for k in (OLD, NEW)},
                       "curation/pointing_table.parquet": sha256(campaign / "curation/pointing_table.parquet"),
                       "flags/v3/flag_bits.json": sha256(campaign / "flags/v3/flag_bits.json")},
            "height": {"era": args.era, "rows": len(t), "mode_table_eras": era_counts}},
        "params": {k: v_ for k, v_ in vars(args).items() if k not in ("version", "out_dir")},
        "bit7": {"low_band_samples_added_frac": float(added.mean()),
                 "added_untested_frac": float(untested[added].mean())},
        "selection_present": selection,
        "results": res}, indent=1))


if __name__ == "__main__":
    main()
