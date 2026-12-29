# pointing — Marjum 2026-07 pointing-table generator

Builds the campaign pointing solution: fuses the per-sample motor/IMU
telemetry embedded in the correlator files into one az/el/height timeline
with quality flags. This is the source of `pointing_table.parquet` /
`pointing_table.schema.json` — the campaign repo's copy at
`~/projects/eigsep/marjum-2026-07/curation/` is regenerated from here, not
the other way around; treat this directory as upstream of that one.

## Pipeline, in run order

| Script | Does |
|---|---|
| `extract.py` | Pulls the per-sample `metadata/<sensor>` streams out of the correlator files. |
| `fuse.py` | Fuses the extracted streams into one az/el/height timeline, per this campaign's empirically-established sensor roles (which sensor is trusted for which axis/era). |
| `build_table.py` | Builds the final table: fused az/el/height, per-sample uncertainty, raw per-sensor values for audit, and quality flags (schema in `../../../../../marjum-2026-07/curation/pointing_table.schema.json`). |
| `make_residual_figures.py` | Residual figures for the pointing-table memo (`MEMO-002`). |
| `tests/` | `python -m pytest tests` (needs `picohost`): v6's tilt and elevation on synthetic sweeps calibrated with `picohost.imu_geometry.fit_el_calibration`, through `build_table.build`, v6's flag and quality rules on synthetic rows, v7's fused elevation and raster offset, and v8's wrap-straddle reconstruction (`test_v7_el_fused.py`; the table fixture's raster has a 50 ms fused-output lag). |
| `scan_imu_liveness.py` | Diagnostic: IMU sensor liveness across the campaign — distinct from (and a correction to a near-misreading of) the curation mode table's `az_alive`/`el_alive`, which is motor telemetry presence, not IMU liveness. |

## Recent changes

- 2026-12-23: v8 reconstructs `el_fused_deg` where the recorded roll is the recorder's linear mean across ±180°, instead of keeping the wrong value under a flag. The mean of n records with k beyond the wrap is the true circular mean minus 360°·k/n; the IMU gives 2 or 3 records per integration here, so a straddling row reads 0° (n = 2) or ±60° (n = 3) plus the true offset from ±180°, and `fuse.reconstruct_straddle` recovers the circular mean from the row's own value. The value must lie within 10° of 0° or ±60° (largest seen: 4.7° in roll, 8.0° in yaw). The neighbours only confirm the branch: the clean rows on either side are at most 3.5 s apart and one is within 30° of the result. Flag bit 17, formerly `FUSED_WRAP_STRADDLE`, is now `FUSED_WRAP_RECONSTRUCTED` (610 roll and 459 yaw straddles); the new bit 18 `FUSED_WRAP_UNRESOLVED` marks straddles whose split or branch is not clear, which keep the recorded value (2 roll, all-zero first records after a gap; 1 yaw, with the pitch near -90°). On the reconstructed roll rows `el_fused_deg - el_deg` is +0.11° in the mean with 0.81° scatter and none exceeds 10° (all did in v7); `fuse.interpolate_straddle`, a check that interpolates between the neighbours instead, agrees to 1.6° rms in roll. Yaw follows the same rule but enters no column. Only `el_fused_deg` and `flags` change, on straddling rows.
- 2026-12-09: v7 adds `el_fused_deg` (the elevation of the IMU's fused output, from the recorded `imu_el` pitch and roll through the same calibration as `el_deg`) and `el_offset_deg` on the 07-17 raster (NaN elsewhere): `el_fused_deg - el_deg` split into a constant, a lag term k·(d el/dt) (k fitted on the raster, -41.3 ± 1.8 ms), an elevation-locked profile (5° bins per sweep direction) and a sample-to-sample remainder; `el_offset_deg` is the lag term plus the remainder, so `el_deg + el_offset_deg` carries the box's sway the accelerometer misses while keeping its zero and elevation calibration (`fuse.el_offset`; k, its errors and the profile in the provenance block `el_fused_v7`). Flag bit 17 `FUSED_WRAP_STRADDLE` marks rows whose recorded roll or yaw is the recorder's linear mean across ±180° (`fuse.wrap_straddle`); `el_offset_deg` is NaN on roll straddles (none on the raster; 30 yaw straddles there, and yaw does not enter the elevation). `quality` and every other column are unchanged.
- 2026-11-04: v6 adds `tilt_deg` (the axle's tilt from horizontal, `TxGeometryModel`'s tau, per sample) and `tilt_sigma_deg` from the along-axle component of the averaged `imu_el` acceleration, with the axle fitted on the 07-17 raster and the sign fixed by the raster beam fit's +4.74 deg. `el_deg` is recomputed from the same accelerations through the campaign's firmware calibration, which removes the recorder's linear-mean wrap glitch near +/-180 deg (flag bit 15 `EL_WRAP_CORRECTED`); bit 14 `IMU_NOT_QUASI_STATIC` marks | |a|/g - 1 | > 2 %, and bit 16 `EL_UNDEFINED_TILT` marks |tilt| > 60 deg (gravity near the axle, el ill-conditioned). `quality` (`build_table.quality_from_flags`): bits 14 and 16 set 'suspect'; on `EL_WRAP_CORRECTED` rows `EL_SOLUTION_GLITCH` no longer does (the glitch is in the firmware mean, which `el_deg` no longer uses; the bit stays set); `UNCOMMANDED_MOTION` runs on the accelerometer el instead of the firmware mean, whose wrap glitches set it on parks and commanded slews. `imu_el_deg`, `az_deg` and every other column are unchanged. The generator now imports `picohost.imu_geometry`.
- 2026-10-28: v5 negates the derived azimuth (`AZ_SENSE = -1` in `build_table.py`) because the azimuth is left-handed about the boresight (memos 002, 003). `az_deg` now goes into `eigsep_base.rotations.mount_rotation` as is; the raw motor/pot columns keep the sensors' sense.
- 2026-09-15 (`software-engineer`): added this file (README-convention
  retrofit, fleet-wide consolidation pass) — this generates the pointing
  table touched throughout B15's schema-v1.1 work and had no README.
