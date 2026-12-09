#!/usr/bin/env python3
"""Build the campaign observing-mode table for marjum-2026-07.

One row per contiguous window in which every classified mode axis is constant:

    height era | wiring phase | rotation state | orientation bin |
    box-air 1 MHz EMI | transmitter | corr_acc_len | RF switch state | validity

The two comb axes (memo 001, "Combs, and which one is the transmitter"):

``boxair_emi``   box-air's 1.000 MHz self-EMI comb (07-16 01:16:57-16:49:03,
                 box-air only, gone when the Panda was power-cycled). Detected
                 per file from ``file_state.csv``'s ``a*_comb4mhz_score``.
                 Before memo 001 this column was called ``tx_comb`` and was
                 read as the transmitter; the values are unchanged.
``transmitter``  the beam-mapping transmitter's 8-channel comb (1.953125 MHz,
                 channels == 0 mod 8), "on" / "off" / "partial" per file from
                 box-gnd's per-integration episodes
                 (``curation/transmitter_transitions_boxgnd.jsonl`` over the
                 block trace ``flags/diag/transmitter_per_integration_boxgnd.jsonl``).
                 "partial" means the file holds both on and off blocks. Files
                 closing before the trace starts (07-17 15:37:44) are "off":
                 memo 001's campaign-wide 8-channel contrast first sees the
                 comb at 15:36:22. Files after the trace ends (07-18 03:00:13)
                 are "unknown".

Inputs
------
curation/file_state.csv   per-file scan (see scan_file_state.py)
events.jsonl              field-note timeline (height eras come from here)
curation/transmitter_transitions_boxgnd.jsonl, flags/diag/transmitter_per_integration_boxgnd.jsonl

Outputs
-------
curation/mode_table.jsonl     one JSON object per contiguous mode window
curation/mode_table.provenance.json   generator, commit, inputs, renames
curation/file_modes.csv       per-file mode assignment (regenerable, gitignored)

Why filename time and not header/times
--------------------------------------
`file_state.csv` carries `t_close_unix` read from `header/times`, which is
unreliable: 615 of 5,120 files report May-2026 or 07-09 timestamps because the
F-engine had not re-synced. Filenames are the file CLOSE time and are correct.
This script derives all time from the filename and records the header-vs-filename
discrepancy as a diagnostic (`hdr_time_bad`) rather than trusting it.

Usage
-----
    python curation/build_mode_table.py
    python curation/build_mode_table.py --az-tol 2.0 --summary
"""

from __future__ import annotations

import argparse
import os
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eigsep_data.paths import get_campaign_root


def _campaign_root():
    """Campaign root; ``MARJUM_DATA_ROOT`` wins, else the package setting.

    This script anchored on its own ``__file__`` until it moved out of
    the campaign tree on 2026-09-19.
    """
    env = os.environ.get("MARJUM_DATA_ROOT")
    if env:
        return Path(env)
    return get_campaign_root(required=True)


CAMPAIGN_ROOT = _campaign_root()
CSV_IN = CAMPAIGN_ROOT / "curation" / "file_state.csv"
EVENTS = CAMPAIGN_ROOT / "events.jsonl"
JSONL_OUT = CAMPAIGN_ROOT / "curation" / "mode_table.jsonl"
CSV_OUT = CAMPAIGN_ROOT / "curation" / "file_modes.csv"
PROV_OUT = CAMPAIGN_ROOT / "curation" / "mode_table.provenance.json"
TX_TRANSITIONS = CAMPAIGN_ROOT / "curation" / "transmitter_transitions_boxgnd.jsonl"
TX_TRACE = CAMPAIGN_ROOT / "flags" / "diag" / "transmitter_per_integration_boxgnd.jsonl"

FNAME_RE = re.compile(r"corr_(\d{8})_(\d{6})Z")

# --------------------------------------------------------------------------
# Height eras. Sources: field notes via events.jsonl (category "mechanical"),
# and the box-air/box-gnd 04 coherence on live box-air rows (C28 cross-check
# of the field notes and CHB's timeline, 2026-10-17). Field notes give day- or
# hour-level granularity for the lifts. LIDAR cannot supply them -- only 244
# of 5,120 files carry a reading and the rangefinder saturates at 250 m.
#
# "unknown" marks intervals with no box-air data during a move (the recorder
# gap of the Jul 15 lift; box-air off after the Jul 16 and Jul 17 lowerings)
# or with a move in progress; the pointing table leaves their nominal height
# unset. Box-air is never lifted unpowered (it cannot be switched on once
# suspended), so a box-air outage that starts low stays low. Coherence edges are good to about +-20 min.
# Jul 16 17:27-19:15 MDT the box is on the ground with the antenna tilted for
# tests (CHB; IMU el about -70 deg). The raise pauses at the ~30 m coherence
# level (the note's "partial raise to 30 m first") and reaches the ~87.5 m
# night level by ~20:15 MDT, so the field note's 20:30 MDT is kept.
#
# "~91m-reraise" is the configuration after the 07-17 battery re-raise: the S11
# terrain echo puts it 0.57 +- 0.17 m above the first lift to final height
# ("~91m"), so consumers that use heights must not treat them as one.
#
# Hauls from box-air's accelerometer ("imu:" tags). A haul row has
# | |a|/g - 1 | > 2 % (g = 9.80665 m/s^2) with both motor counts unchanged
# from the previous and the next row; rows within 60 s form one event, an
# event needs >= 5 rows over >= 5 s, and events within 10 min are one haul.
# The haul runs from its first to its last such row. Filenames are file
# CLOSE times, so "unknown" starts at the haul start (the file holding it
# closes later) and the next era at the close time of the first file that
# opens after the haul ends.
#
# 07-17 lift to final height: 18:26:49-18:28:21 UTC, up to 19 %, the only
# event between 17:00 and 19:56 UTC; the field note's 12:50 MDT is about
# 22 min late. The haul is in corr_20260717_182723Z and _182932Z ("unknown");
# ~91m starts with corr_20260717_183141Z.
#
# 07-16 evening raise: two hauls, 01:14:14-01:30:47 and 01:46:24-02:24:52
# UTC (bursts of about 4 min, up to 22 %), with the pause at the
# intermediate level between them. They match the coherence edges (leaves
# the ground class at 19:15-19:20 MDT, at the ~87.5 m level by ~20:15 MDT).
# Excursions before 01:14 are handling on the ground (box tilted for tests).
# ~87.5m starts with corr_20260717_022747Z.
#
# The fall at the end: 03:02:13-03:04:01 UTC, |a|/g down to 0.26 (free fall)
# before the IMU stops; the last four files are "unknown".
#
# Kept: the 07-15 lift (no IMU rows in the recorder gap), the 07-17 battery
# lowering and re-raise (box-air's IMU off from 21:28:32 to 07-18 01:10:17
# UTC), and the 07-16 lowering. Its accelerometer shows handling from 15:27
# to 16:37 UTC and a short event at 14:47 UTC, minutes after the RF-chain
# reboot; whether the box came down for that reboot is not settled by the
# accelerometer, so the power-off time is kept.
#
# Each entry: (start_utc_inclusive, label, source_tag); times in UTC, MDT+6 h.
# --------------------------------------------------------------------------
HEIGHT_ERAS = [
    ("2026-07-12T00:00:00Z", "~2m",     "fieldnotes:deflection-0.97m-loaded-160lb"),
    ("2026-07-15T21:29:00Z", "unknown", "recorder-gap-1529-1711-MDT-7/15:lifted-with-boxair-on"),
    ("2026-07-15T23:11:00Z", "~30m",    "coherence:suspended-from-1711-MDT-7/15"),
    # Jul 16 morning: box-air came down to the ground for the power cycle
    # (field notes), at a time nobody recorded.  The accelerometer shows
    # handling from 14:47:37 UTC (5 min after the 08:42 MDT RF-chain
    # reboot) and hauling 15:27-16:37 UTC; with no way to tell when it
    # left ~30 m, the whole stretch from the first event is "unknown".
    ("2026-07-16T14:47:37Z", "unknown", "imu:handling-from-144737Z;fieldnotes:lowered-morning-7/16"),
    ("2026-07-16T23:27:00Z", "~2m",     "fieldnotes:on-ground-tests-1727-1915-MDT-7/16"),
    ("2026-07-17T01:14:14Z", "unknown", "imu:raise-accel-011414-022452Z;coherence:pause-at-30m"),
    ("2026-07-17T02:27:47Z", "~87.5m",  "imu:raise-accel-011414-022452Z;fieldnotes:raised-87.5m-by-2030-MDT-7/16"),
    ("2026-07-17T18:26:49Z", "unknown", "imu:lift-accel-182649-182821Z"),
    ("2026-07-17T18:31:41Z", "~91m",    "imu:lift-accel-182649-182821Z;fieldnotes:final-height-91m"),
    ("2026-07-17T21:28:00Z", "unknown", "fieldnotes:battery-out-lowered-1528-MDT-7/17"),
    ("2026-07-17T23:41:00Z", "~2m",     "coherence:ground-class-1741-1823-MDT-7/17"),
    ("2026-07-18T00:23:00Z", "unknown", "coherence:re-raise-1823-1854-MDT-7/17"),
    ("2026-07-18T00:54:00Z", "~91m-reraise", "coherence:suspended-from-1854-MDT-7/17;S11:+0.57m-above-first-lift"),
    ("2026-07-18T03:02:13Z", "unknown", "imu:fall-accel-030213-030401Z"),
]

# Box-air 1 MHz EMI detection. a*_comb4mhz_score (a 16.4-channel harmonic sum
# that the 1.000 MHz comb lights up) is strongly bimodal: ~0.06 when the comb
# is absent, ~28-35 when present. Any threshold in between works.
BOXAIR_EMI_THRESHOLD = 1.0

# motor_*_std is exactly 0.0 when the axis is parked for the whole file and
# nonzero (>=30 at the 5th percentile) while slewing. Exact-zero is the test.
PARKED_STD = 0.0

# Default azimuth clustering tolerance, in potmon_az units. The pot reading is
# continuous and noisy, so "distinct orientation" requires a tolerance.
DEFAULT_AZ_TOL = 2.0


def _jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    return [r for r in rows if "provenance" not in r]


def transmitter_states() -> dict:
    """Per-file transmitter state from box-gnd's per-integration episodes.

    A block is "on" if its (file, block) lies inside an episode's
    [(file_start, block_start), (file_end, block_end)] span, in the same
    (file, block) order the episodes were derived in. A file is "on" if every
    block is on, "off" if none is, "partial" otherwise. Files before the
    trace are "off" (memo 001: first on 07-17 15:36:22); files after it, or
    missing from it, are "unknown" -- see ``state_for`` below.
    """
    eps = [((e["file_start"], e["block_start"]), (e["file_end"], e["block_end"]))
           for e in _jsonl(TX_TRANSITIONS)]
    blocks: dict[str, list[bool]] = {}
    for r in sorted(_jsonl(TX_TRACE), key=lambda r: (r["file"], r["block"])):
        k = (r["file"], r["block"])
        blocks.setdefault(r["file"], []).append(any(a <= k <= b for a, b in eps))
    first, last = min(blocks), max(blocks)

    class _States(dict):
        def __missing__(self, fn):
            return "off" if fn < first else "unknown"

    out = _States()
    for fn, on in blocks.items():
        out[fn] = "on" if all(on) else ("off" if not any(on) else "partial")
    return out


def short_sha(repo: Path) -> str:
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain",
                            "--", "."], capture_output=True, text=True).stdout.strip()
    return f"{sha}-dirty" if dirty else sha


def filename_time(fn: str) -> float:
    """UTC close time from the filename. Authoritative; see module docstring."""
    m = FNAME_RE.match(fn)
    if not m:
        raise ValueError(f"unparseable filename: {fn}")
    return (
        datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def height_era(ts: float) -> tuple[str, str]:
    label, src = "unknown", "none"
    for start, lab, s in HEIGHT_ERAS:
        if ts >= pd.Timestamp(start).timestamp():
            label, src = lab, s
    return label, src


def live_inputs(phase: str) -> list[str]:
    """Correlator inputs carrying real sky signal, per data/README.md."""
    return {"A": ["3", "4"], "B": ["3", "4"], "C": ["0", "4"]}.get(phase, [])


def classify(df: pd.DataFrame, az_tol: float) -> pd.DataFrame:
    df = df.copy()
    df["t"] = df["file"].map(filename_time)
    # Sort by (time, name), not time alone. Duplicate-suffix files such as
    # corr_20260714_041044Z-1.h5 / -2.h5 / .h5 share a timestamp, and a
    # time-only sort leaves their relative order undefined. Consumers expand
    # window [file_first, file_last] spans against a lexicographic file
    # listing, so the two orderings must agree or files fall through the gaps.
    df = df.sort_values(["t", "file"]).reset_index(drop=True)

    # Diagnostic: header/times disagrees with the filename by > 1 hour.
    hdr = pd.to_numeric(df["t_close_unix"], errors="coerce")
    df["hdr_time_bad"] = (hdr - df["t"]).abs() > 3600

    eras = df["t"].map(height_era)
    df["height_era"] = [e[0] for e in eras]
    df["height_src"] = [e[1] for e in eras]

    # Rotation: parked iff both axes have exactly zero spread within the file.
    az_moving = df["motor_az_std"].fillna(0) > PARKED_STD
    el_moving = df["motor_el_std"].fillna(0) > PARKED_STD
    df["rot_state"] = np.select(
        [az_moving & el_moving, az_moving, el_moving],
        ["az+el-moving", "az-moving", "el-moving"],
        default="parked",
    )
    # Axis liveness: telemetry present at all for that axis in this file.
    # NOTE: these mean "MOTOR telemetry present for this axis", not "the axis
    # works" and NOT "the IMU is usable". pointing-analyst nearly misread them
    # as IMU liveness. The IMU picture is different and worse: imu_az is dead
    # from 07-16 onward, intermittent before, and where alive its yaw drifts
    # +188 deg/hr -- it is not an absolute azimuth reference anywhere in the
    # campaign. Use pointing_table for anything pointing-related.
    df["az_alive"] = df["motor_az_med"].notna()
    df["el_alive"] = df["motor_el_med"].notna()

    # Box-air 1 MHz EMI: on if any live input for the file's phase shows it
    # in the 4 MHz harmonic-sum score.
    comb = pd.Series(False, index=df.index)
    for ph in ("A", "B", "C"):
        sel = df["filter_phase"] == ph
        if not sel.any():
            continue
        cols = [f"a{i}_comb4mhz_score" for i in live_inputs(ph)]
        cols = [c for c in cols if c in df.columns]
        if cols:
            comb |= sel & (df[cols].max(axis=1) > BOXAIR_EMI_THRESHOLD)
    df["boxair_emi"] = np.where(comb, "on", "off")
    df["transmitter"] = df["file"].map(transmitter_states())

    # Orientation bin: cluster parked azimuths to a tolerance. Slewing files
    # get no orientation.
    df["orient_bin"] = pd.NA
    parked = (df["rot_state"] == "parked") & df["potmon_az_med"].notna()
    for (era, phase), grp in df[parked].groupby(["height_era", "filter_phase"]):
        vals = grp["potmon_az_med"].to_numpy()
        order = np.argsort(vals)
        binid = np.empty(len(vals), dtype=int)
        b, anchor = 0, vals[order[0]]
        for rank, i in enumerate(order):
            if vals[i] - anchor > az_tol:
                b += 1
                anchor = vals[i]
            binid[i] = b
        df.loc[grp.index, "orient_bin"] = [f"{era}/{phase}/az{n:03d}" for n in binid]

    df["rfsw"] = df.get("rfswitch_dominant", pd.Series(pd.NA, index=df.index))
    return df


MODE_KEYS = [
    "height_era",
    "filter_phase",
    "rot_state",
    "orient_bin",
    "boxair_emi",
    "transmitter",
    "corr_acc_len",
    "rfsw",
]


def windows(df: pd.DataFrame) -> list[dict]:
    key = df[MODE_KEYS].astype(str).agg("|".join, axis=1)
    grp = (key != key.shift()).cumsum()
    out = []
    for _, g in df.groupby(grp):
        first, last = g.iloc[0], g.iloc[-1]
        # integration_time_s is PER SPECTRUM (0.268 s or 0.537 s); each file
        # holds n_int spectra. Per-file total = integration_time_s * n_int.
        integ = (
            pd.to_numeric(g["integration_time_s"], errors="coerce")
            * pd.to_numeric(g["n_int"], errors="coerce")
        ).sum()
        out.append(
            {
                "t_start_utc": iso(first["t"]),
                "t_end_utc": iso(last["t"]),
                "file_first": first["file"],
                "file_last": last["file"],
                "n_files": int(len(g)),
                "integration_time_s": float(integ) if np.isfinite(integ) else None,
                "height_era": first["height_era"],
                "height_src": first["height_src"],
                "phase": first["filter_phase"],
                "live_inputs": live_inputs(str(first["filter_phase"])),
                "rot_state": first["rot_state"],
                "az_alive": bool(first["az_alive"]),
                "el_alive": bool(first["el_alive"]),
                "orient_bin": None if pd.isna(first["orient_bin"]) else str(first["orient_bin"]),
                "potmon_az_med": None if pd.isna(first["potmon_az_med"]) else float(first["potmon_az_med"]),
                "boxair_emi": first["boxair_emi"],
                "transmitter": first["transmitter"],
                "corr_acc_len": None if pd.isna(first["corr_acc_len"]) else int(first["corr_acc_len"]),
                "rfswitch_dominant": None if pd.isna(first["rfsw"]) else str(first["rfsw"]),
                "n_hdr_time_bad": int(g["hdr_time_bad"].sum()),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--az-tol", type=float, default=DEFAULT_AZ_TOL,
                    help=f"azimuth clustering tolerance in potmon units (default {DEFAULT_AZ_TOL})")
    ap.add_argument("--summary", action="store_true", help="print the orientation-census summary")
    ap.add_argument("--csv-in", type=Path, default=CSV_IN)
    args = ap.parse_args()

    df = classify(pd.read_csv(args.csv_in), args.az_tol)
    wins = windows(df)

    with JSONL_OUT.open("w") as f:
        for w in wins:
            f.write(json.dumps(w) + "\n")
    PROV_OUT.write_text(json.dumps({
        "product": "mode_table",
        "campaign": "marjum-2026-07",
        "generator": "data-analysis/scripts/marjum-2026-07/curation/build_mode_table.py",
        "generator_commit": short_sha(Path(__file__).resolve().parent),
        "inputs": {
            "file_state": args.csv_in.name,
            "transmitter_transitions": TX_TRANSITIONS.name,
            "transmitter_trace": TX_TRACE.name,
        },
        "n_files": int(len(df)),
        "n_windows": len(wins),
        "renamed_from": {
            "columns": {"tx_comb": "boxair_emi"},
            "reason": "the column tracks box-air's 1.000 MHz self-EMI, not the "
                      "transmitter (memo 001); values unchanged",
        },
        "added": {"transmitter": "on/off/partial/unknown per file from box-gnd's "
                                 "per-integration transmitter episodes"},
        "az_tol": args.az_tol,
    }, indent=2) + "\n")
    keep = ["file", "t", "height_era", "filter_phase", "rot_state", "orient_bin",
            "boxair_emi", "transmitter", "corr_acc_len", "rfsw", "hdr_time_bad",
            "potmon_az_med"]
    df[keep].to_csv(CSV_OUT, index=False)

    print(f"{len(df)} files -> {len(wins)} mode windows")
    print(f"  wrote {JSONL_OUT.relative_to(CAMPAIGN_ROOT)}")
    print(f"  wrote {CSV_OUT.relative_to(CAMPAIGN_ROOT)} (gitignored)")
    print(f"  files with unusable header/times: {int(df['hdr_time_bad'].sum())}")

    if args.summary:
        print("\n=== orientation census: parked, box-air EMI off, transmitter off, "
              "per height era + phase ===")
        sci = df[(df.rot_state == "parked") & (df.boxair_emi == "off")
                 & (df.transmitter == "off") & df.orient_bin.notna()].copy()
        sci["integ_s"] = (
            pd.to_numeric(sci["integration_time_s"], errors="coerce")
            * pd.to_numeric(sci["n_int"], errors="coerce")
        )
        for (era, phase), g in sci.groupby(["height_era", "filter_phase"]):
            per = g.groupby("orient_bin").agg(files=("file", "size"), integ_s=("integ_s", "sum"))
            print(f"\n  {era:8s} phase {phase}: {len(per):4d} distinct orientations, "
                  f"{len(g)} files, {per.integ_s.sum()/3600:.2f} h total")
            rich = per[per.integ_s >= 600]
            print(f"      orientations with >=10 min: {len(rich)}   "
                  f"median {per.integ_s.median()/60:.1f} min   "
                  f"max {per.integ_s.max()/3600:.2f} h")


if __name__ == "__main__":
    main()
