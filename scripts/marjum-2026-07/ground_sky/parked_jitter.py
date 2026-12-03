"""Is the raster's short-timescale low-band jitter there when the antenna is parked, and
does it start when the motors do?

Builds ``derived/ground_sky/parked_jitter_vNNNN``. The 07-17 raster's base-regression
residual (``excess_swap.py`` v0002) is 1.2-1.7% of the power against a radiometer
level of 0.11%, correlated over ~5 s and shared across 64-82 MHz. Two tests of
where it comes from:

- **parked**: on spells where the antenna's motors hold still, the same
  statistics (``excess_swap.residual_diagnostics``) of box-air's power, as a
  fractional deviation from a ``--highpass-s`` running mean. Emission that
  varies in time should show there; structure that comes from the pointing
  should not. The first moving window (the raster's first 15 min, power
  including its pointing variation) is put through the same statistics.
- **motors**: in the raster, row-to-row fractional power differences grouped
  by whether the azimuth motor moved between the rows, was still but within
  3 s of moving, or had been still longer (then split by the elevation motor),
  and the same statistics in ``--onset-s`` before and after the first motor
  motion.

Each is computed under the default ``flags@v3`` mask (any bit but 9 and 10, as
``excess_swap.py``) and with only nonpositive samples masked; the fraction the
default mask keeps is recorded. Channels and frequencies are those of
``excess_swap.py`` (six channels at offsets 3-5 either side of each beam slice).

Motor positions come from ``curation/pointing_table.parquet``
(``motor_az_deg``, ``motor_el_deg``); a spell is parked where both stay within
0.5 deg of their median. As ``excess_swap.py``, point
``EIGSEP_CAMPAIGN_ROOT`` at a campaign whose pointing table is v5.

Run::

    export EIGSEP_CAMPAIGN_ROOT=/path/to/marjum-2026-07
    python parked_jitter.py v0001
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import eigsep_data
from eigsep_data import MetadataIndex

from common import CHANNEL_MHZ, HERE, campaign_root, era_of_files, git_rev, sha256
from excess_swap import residual_diagnostics

# (label, start, stop): parked spells, then the raster's first 15 min
WINDOWS = [
    ("parked_0717_1242", "2026-07-17T12:42:00Z", "2026-07-17T13:45:00Z"),
    ("parked_0717_1447", "2026-07-17T14:47:00Z", "2026-07-17T15:30:00Z"),
    ("parked_0717_1726", "2026-07-17T17:26:00Z", "2026-07-17T17:47:00Z"),
    ("parked_0717_1910", "2026-07-17T19:10:00Z", "2026-07-17T19:53:00Z"),
    ("parked_0717_2019", "2026-07-17T20:19:00Z", "2026-07-17T20:25:20Z"),
    ("raster_first_15min", "2026-07-17T20:26:30Z", "2026-07-17T20:41:30Z"),
]
FREQS = [64.453125, 70.3125, 74.21875, 82.03125, 125.0, 140.625, 162.109375]   # excess_swap v0002's
LOW = slice(0, 4)


def load(campaign, a, b, motors):
    """Rows of box-air (RFANT) in [a, b): times, files, the per-frequency power under
    the default mask and unmasked, the default mask's kept fraction, and the motors."""
    B = MetadataIndex(campaign / "data").select(time=(a, b)).load_bundle(
        antenna="box-air", products=["flags@v3"])
    ch = np.rint(B.freqs_mhz / CHANNEL_MHZ).astype(int)
    D = B.data.astype(float)
    bad = ((B.flags.astype(np.uint16) & ~np.uint16((1 << 9) | (1 << 10))) != 0) | (D <= 0)
    ok = (B.meta.rfswitch == "RFANT").to_numpy() & (B.t >= a) & (B.t < b)
    D, bad = D[ok], bad[ok]
    sel = [np.isin(np.abs(ch - int(round(x / CHANNEL_MHZ))), [3, 4, 5]) for x in FREQS]
    raw = np.where(D > 0, D, np.nan)
    t = B.t[ok]
    m = (motors.t_utc_s > a - 5) & (motors.t_utc_s < b + 5)
    mz = motors[m]
    return {"t": t, "file": B.meta.file.to_numpy()[ok],
            "default": np.array([np.nanmean(np.where(bad[:, s], np.nan, D[:, s]), 1) for s in sel]),
            "none": np.array([np.nanmean(raw[:, s], 1) for s in sel]),
            "kept": np.array([(~bad[:, s]).mean(1) for s in sel]),
            "maz": np.interp(t, mz.t_utc_s, mz.motor_az_deg), "mel": np.interp(t, mz.t_utc_s, mz.motor_el_deg)}


def highpass(t, y, width):
    """Fractional deviation of y from its running mean over ``width`` seconds (finite rows)."""
    out = np.full_like(y, np.nan)
    m = np.isfinite(y)
    tm, ym = t[m], y[m]
    c = np.concatenate([[0], np.cumsum(ym)])
    lo, hi = np.searchsorted(tm, tm - width / 2), np.searchsorted(tm, tm + width / 2)
    out[m] = ym / ((c[hi] - c[lo]) / (hi - lo)) - 1
    return out


def low_summary(diag):
    """The 64-82 MHz numbers the memo quotes from a residual_diagnostics record."""
    per = diag["per_freq"][LOW]
    cd = np.array(diag["corr_row_diff"])[LOW, LOW]
    off = cd[np.triu_indices(4, 1)]
    return {"row_diff_mad_frac": [p["row_diff_mad_frac"] for p in per],
            "row_diff_tail_frac": [p["row_diff_tail_frac"] for p in per],
            "acf_5s": [p["acf"]["5"] for p in per],
            "corr_row_diff_low": [float(np.nanmin(off)), float(np.nanmax(off))]}


def angdiff(x):
    d = np.abs(np.diff(x)) % 360
    return np.minimum(d, 360 - d)


def group_stats(d, kept_pairs):
    """Row-to-row fractional differences d (nfreq, npair) of one group: robust scatter per
    frequency (divided by sqrt 2, as a per-row level), the fraction of pairs whose mean
    64-82 MHz jump exceeds 0.5%, and the 64-82 MHz correlation range."""
    lo = d[LOW]
    mad = 1.4826 * np.median(np.abs(lo - np.median(lo, 1, keepdims=True)), 1) / np.sqrt(2)
    c = np.corrcoef(lo)[np.triu_indices(4, 1)]
    return {"n_pairs": int(d.shape[1]), "row_diff_mad_frac": mad.tolist(),
            "shared_jump_frac": float(np.mean(np.abs(lo.mean(0)) > 0.005)),
            "corr_low": [float(c.min()), float(c.max())],
            "default_mask_kept_low": float(kept_pairs.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("version")
    ap.add_argument("--raster", nargs=2, default=["2026-07-17T20:19:00Z", "2026-07-17T21:28:40Z"],
                    help="span holding the last parked minutes and the raster, for the motor tests")
    ap.add_argument("--highpass-s", type=float, default=300.0)
    ap.add_argument("--onset-s", type=float, default=120.0)
    ap.add_argument("--still-deg", type=float, default=0.5)
    ap.add_argument("--move-deg", type=float, default=0.05)
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()

    campaign = campaign_root()
    out_dir = args.out_dir or campaign / "derived/ground_sky" / f"parked_jitter_{args.version}"
    if (out_dir / "parked_jitter.json").exists():
        sys.exit("exists; versions are immutable")
    table = campaign / "curation/pointing_table.parquet"
    motors = pd.read_parquet(table, columns=["t_utc_s", "motor_az_deg", "motor_el_deg"]).dropna()
    motors = motors.sort_values("t_utc_s")

    windows = []
    for label, a, b in WINDOWS:
        w = load(campaign, pd.Timestamp(a).timestamp(), pd.Timestamp(b).timestamp(), motors)
        parked = label.startswith("parked")
        keep = np.ones(len(w["t"]), bool)
        if parked:
            for k in ("maz", "mel"):
                keep &= np.abs(w[k] - np.median(w[k])) < args.still_deg
        eras, n = np.unique(era_of_files(w["file"][keep], campaign), return_counts=True)
        rec = {"label": label, "start": a, "stop": b, "parked": parked, "rows": int(keep.sum()),
               "rows_dropped_moving": int((~keep).sum()),
               "eras": {str(e) or "(none)": int(c) for e, c in zip(eras, n)},
               "motor_az_deg": float(np.median(w["maz"][keep])), "motor_el_deg": float(np.median(w["mel"][keep])),
               "default_mask_kept": w["kept"][:, keep].mean(1).tolist()}
        for mask in ("default", "none"):
            t = w["t"][keep]
            R = np.array([highpass(t, y, args.highpass_s) for y in w[mask][:, keep]])
            diag = residual_diagnostics(R, t, FREQS)
            rec[mask] = {"diagnostics": diag, "low": low_summary(diag)}
        windows.append(rec)
        lo = rec["default"]["low"]
        print(f"{label:20s} {rec['rows']:5d} rows {rec['eras']}  MAD64-82 "
              + " ".join(f"{100 * x:.3f}" for x in lo["row_diff_mad_frac"])
              + f"%  corr {lo['corr_row_diff_low'][0]:+.2f}..{lo['corr_row_diff_low'][1]:+.2f}"
              + f"  | unmasked MAD " + " ".join(f"{100 * x:.3f}" for x in rec["none"]["low"]["row_diff_mad_frac"])
              + f"  corr {rec['none']['low']['corr_row_diff_low'][0]:+.2f}..{rec['none']['low']['corr_row_diff_low'][1]:+.2f}",
              flush=True)

    # motors: row pairs in the raster span, grouped by motor motion
    a, b = (pd.Timestamp(x).timestamp() for x in args.raster)
    w = load(campaign, a, b, motors)
    t = w["t"]
    tau = float(np.median(np.diff(t)))
    i = np.where(np.diff(t) < 1.5 * tau)[0]
    daz, del_ = angdiff(w["maz"])[i], angdiff(w["mel"])[i]
    azmov, elmov = daz > args.move_deg, del_ > args.move_deg
    near = np.zeros(len(t), bool)
    near[i[azmov]] = True
    near = np.convolve(near, np.ones(2 * int(round(3 / tau)) + 1), "same") > 0
    kept_pairs = w["kept"][LOW][:, i].mean(0)
    moved = i[azmov | elmov]
    t_onset = float(t[moved[0]])
    groups = {"az_moving": azmov, "az_still_within_3s": ~azmov & near[i],
              "az_still_3s_el_moving": ~near[i] & elmov, "both_still": ~near[i] & ~elmov,
              "before_onset": t[i] < t_onset, "after_onset_first": (t[i] >= t_onset) & (t[i] < t_onset + args.onset_s)}
    groups["before_onset"] &= t[i] >= t_onset - args.onset_s
    motor = {"t_onset_utc": pd.Timestamp(t_onset, unit="s", tz="UTC").isoformat(), "tau_s": tau,
             "az_moving_pair_frac": float(azmov.mean()), "el_moving_pair_frac": float(elmov.mean()), "groups": {}}
    for mask in ("default", "none"):
        Y = w[mask]
        d = (Y[:, i + 1] - Y[:, i]) / Y[:, i]
        motor["groups"][mask] = {}
        for g, m in groups.items():
            ok = m & np.all(np.isfinite(d[LOW]), 0)
            motor["groups"][mask][g] = group_stats(d[:, ok], kept_pairs[ok])
    for g, s in motor["groups"]["none"].items():
        print(f"{g:24s} n {s['n_pairs']:5d}  MAD64-82 " + " ".join(f"{100 * x:.3f}" for x in s["row_diff_mad_frac"])
              + f"%  shared>0.5% {100 * s['shared_jump_frac']:.1f}%  corr {s['corr_low'][0]:+.2f}..{s['corr_low'][1]:+.2f}"
              + f"  default keeps {100 * s['default_mask_kept_low']:.0f}%", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "parked_jitter.json").write_text(json.dumps({
        "provenance": {
            "product": "ground_sky_parked_jitter", "version": args.version,
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": "data-analysis/scripts/marjum-2026-07/ground_sky/parked_jitter.py",
            "argv": sys.argv[1:],
            "code": {"data-analysis": git_rev(HERE), "eigsep_data": git_rev(eigsep_data.__path__[0])},
            "inputs": {"curation/pointing_table.parquet": sha256(table)}},
        "params": {k: v for k, v in vars(args).items() if k not in ("version", "out_dir")},
        "freqs_mhz": FREQS, "windows": windows, "motors": motor}, indent=1, default=float))


if __name__ == "__main__":
    main()
