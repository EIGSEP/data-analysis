# marjum-2026-07 product generators and one-off studies

Moved here from `marjum-2026-07/{curation,flagging,experiments,analysis}/`
on 2026-09-19. The campaign repository holds data products and
annotations; the code that generates them lives here, and the reusable
parts live in `eigsep_data`.

## Point at a campaign first

Nothing here anchors on its own `__file__` any more — these scripts used
to sit inside the campaign tree and walk up to it. Set the campaign once:

```sh
export EIGSEP_CAMPAIGN_ROOT=/path/to/marjum-2026-07
```

or in Python, `eigsep_data.set_campaign_root(...)`. The older
`MARJUM_DATA_ROOT` still wins where it was already honoured, for a
worktree that lacks the gitignored raw data.

## Layout

| Directory | What it generates |
|---|---|
| `curation/` | The campaign's tracked tables: `file_state.csv`, `mode_table.jsonl`, `cal_windows.jsonl`, `boundaries.jsonl`, the comb tables (`boxair_emi_presence`, `transmitter_presence`, `comb_eras`, `beamscan_comb_identity`, `boxair_emi_matched`), `overflow_channels.jsonl`. |
| `flagging/` | B15/B16 flag studies, the comb inventory, the box-gnd transmitter per-integration trace and on/off episodes (`scan_transmitter_per_integration.py`, `derive_transmitter_transitions.py`), `make_figures.py` for flags/v0, and the B16 DPSS trial. |
| `experiments/` | The B10 natural-experiment scan/summary pairs behind MEMO-005…011. |
| `b3/` | The beam mode-budget / horizon-sensitivity study, formerly `marjum-2026-07/analysis/b3/`. |
| `tcal/` | The `derived/tcal/` box-air temperature calibration: build and validate. |
| `ground_sky/` | Ground temperature and sky solved from an assumed beam (`eigsep_sim.design_matrix`); for now, the degeneracy study on the real geometry. |
| `geometry/` | The geometry posterior v0004 drivers (prepare, chains, audit, finalize, GPS review) behind memo 002; the model code is in `eigsep_terrain`. |
| `terrain-legacy/` | Hash-pinned source archive for superseded Marjum camera, LIDAR, transmitter, and MCMC studies; historical code, not a current generator. |

Outputs still land in the campaign repository, beside the data they
describe. These scripts write there; they do not keep their own copies.

## Comb names

Memo 001 ("Combs, and which one is the transmitter") names the two combs;
code here uses its names. The **transmitter** is the 8-channel
(1.953125 MHz) comb on channels == 0 mod 8 from 07-17 15:36:22, on both
antennas. **`boxair_emi`** is box-air's own 1.000 MHz self-EMI on 07-16
01:16:57-16:49:03. Before 2026-10-03 these scripts called them the other way
round ("digital self-comb" for the transmitter, "tx"/`tx_comb`/`tx_on` for
the EMI). Renamed in that change:

| Old | New |
|---|---|
| `curation/scan_tx_presence.py` → `tx_presence.jsonl` (`tx_on`) | `scan_boxair_emi_presence.py` → `boxair_emi_presence.jsonl` (`boxair_emi`) |
| `curation/build_self_comb_presence.py` → `self_comb_presence.jsonl` | `build_transmitter_presence.py` → `transmitter_presence.jsonl` (`transmitter`) |
| `curation/scan_tx_comb.py` → `tx_comb_eras.jsonl` | `scan_comb_eras.py` → `comb_eras.jsonl` |
| `curation/build_tx_state_matched.py` → `tx_state_matched.jsonl` (`tx_state`) | `build_boxair_emi_matched.py` → `boxair_emi_matched.jsonl` (`boxair_emi_state`); it detects the 1 MHz EMI, so it is kept under that name, not retired |
| `flagging/scan_self_comb_per_integration.py`, `derive_self_comb_transitions.py` | `scan_transmitter_per_integration.py`, `derive_transmitter_transitions.py` |
| `mode_table.jsonl` column `tx_comb` | `boxair_emi`, plus a new `transmitter` column |
| `b15_event_survey.self_comb_channel_mask` | `comb_teeth_channel_mask` (old name kept as an alias) |

Frozen scripts in `debug/` and the notebooks keep the old names.

## What is *not* here

`detectors.py`, `build_masks.py`, `validate.py` and `select_files.py`
moved into `eigsep_data` — they have callers beyond any one study, and
`eigsep_data.products.flags` was already the reader for what
`build_masks` writes. Import them:

```python
from eigsep_data.flagging import detectors, build_masks, validate
from eigsep_data import select_files
```

## B16 is a trial, not production

`flagging/b16_dpss_model.py`, `package_dpss_into_mask.py` and
`run_b16_full_campaign.py` are here rather than in `eigsep_data`
deliberately. The product's own manifest says "not validated for
production use as-is", refinement made the fit worse for nearly every
file (1/28, 0/28 improved), and its output bit in `flags/v2` has a known
uncentred-threshold defect. See `marjum-2026-07/flags/v2/README.md`.

## Beam fits (top level)

| Script | Role |
|---|---|
| `fit_beam.py` | Thin driver on `eigsep_data.beam_mapping`; generator of `derived/beam/empirical_raster_v0012` onward. Campaign choices (raster window, pointing, flags, site geometry) live here, the method in the package. Antenna and transmitter come from the geometry release `imgs/fits/v0004_marjum_geometry` (v0013 onward; v0012 used v0001 and `curation/transmitter_position.json`). `--concentration-min legacy` uses the v0009–v0011 background (15 DPSS modes, which cannot represent a constant); the default 1e-6 keeps 21. |
| `build_tooth_selection.py` | Thin driver on `beam_mapping.tx_teeth.select_teeth`; builds `derived/beam/tooth_selection_vNNNN.{json,csv}`. With `--concentration-min legacy` it reproduces `tooth_selection_v0002` exactly; the corrected background selects the same 64 teeth. |
| `build_raster_flags.py` | Builds `derived/beam/raster_flags_v0001.npz`. |

The generators of v0008–v0011 and `tooth_selection_v0001/v0002` (`fit_beam_legacy.py`,
`empirical_beam.py`, `empirical_beam_spectral_no_el0.py`, `tooth_background.py`,
`build_tooth_selection_legacy.py`) are frozen in `debug/`, byte-identical to the hashes
those products record.

Superseded generators are in `debug/` (see `debug/README.md`).

## Terrain (top level)

| Script | Role |
|---|---|
| `build_dem_sw_mosaic.py` | Builds the float32 DEM mosaics on the v0002 grid from the 0.5 m 3DEP tiles, keeping a base version pixel for pixel: `derived/dem/v0003` with the defaults (4 x 5 tiles, 1 km more to the west and south of v0002), `derived/dem/v0004` with `--version v0004 --base v0003 --north 38 48` (v0003 plus 6 km to the south). |
| `build_horizon_profiles.py` | Traces `curation/horizon_profiles_vNNNN` from the geometry release antenna on a DEM cache (`--dem`). |
| `coverage_certificate.py` | Checks, bearing by bearing on the USGS 1 arc-second DEM, that terrain beyond the DEM cannot rise above a traced horizon; writes `curation/horizon_profiles_vNNNN_coverage.{json,npz}` and exits non-zero if any bearing can rise. |

## Recent changes

- 2026-12-09: `fit_beam.py --elevation corrected` fits the raster with `el_deg + el_offset_deg` from pointing table v7 (the IMU's fused output's lag term and sample-to-sample remainder about the accelerometer elevation; it asserts the offset is finite on every fitted row and saves it in `diagnostics.npz`); provenance `elevation` records the mode, the offset's mean and rms, and the table's fitted lag k. The default, `--elevation accelerometer`, fits `el_deg` as before. `fit_beam.py` accepts pointing v5, v6 or v7.
- 2026-11-04: beam v0018 (CHB): `fit_beam.py` defaults to `--tilt fixed-imu` and `raster_flags_v0002`. The fitted tilt predicts the held-out stripes no better than τ_IMU, so the lean is not fitted; the fitted-tilt variant (`--tilt fit`) goes in `<output>/variant_fitted_tilt`, and provenance `tilt.configuration` names it. `--flags none` fits without raster flags (the reference a flags product is built on). `build_raster_flags.py` takes `--reference`, `--version` and `--exclude-fit-channels` and finds the campaign through `EIGSEP_CAMPAIGN_ROOT`; `raster_flags_v0002` is built on a PCA fit to the pointing v6 raster without flags (46 teeth of v0001, the same four excluded from the fitting set), so it covers the near-nadir rows v6 recovers. Fits on v5 (v0017 and earlier) need `--tilt fit --flags .../raster_flags_v0001.npz`.
- 2026-11-04: `fit_beam.py` accepts pointing table v5 or v6 (`--pointing`, default `curation/pointing_table.parquet`; provenance records its path and sha256). On v6 it reports the IMU's axle tilt τ_IMU (the 1/σ²-weighted mean of `tilt_deg` over the rows the fit keeps; σ the table's axis term, `sensor_sigmas_deg['tilt_axis']`, with the averaged accelerometer noise) and the lean τ_fit − τ_IMU, with τ_fit's error from a delete-one-stripe jackknife of the selected geometry candidate over the training stripes (`tilt_jackknife.csv`), in `provenance.json` (`tilt`) and as a `geometry_tilt` entry at the end of `optimization.json`. `--tilt fixed-imu` holds the tilt at τ_IMU and fits the other corrections; the held tilt is carried in `params[5]`, where the fitted tilt is. With the defaults, a run on v5 reproduces `empirical_raster_v0017` to the joint fit's solver tolerance. `empirical_raster_v0018` is v0017 on pointing v6.
- 2026-10-31: `fit_beam.py --penalty dpss=1e-2` fixes a basis's spectral penalty instead of applying the 1% rule; every penalty is still fitted and scored. The rule chose DPSS 1e-3 for `empirical_raster_v0016`, whose exported beam at 64-75 MHz has a lobe about 60 deg from the boresight at 5x HFSS's peak, which held-out scores cannot see: they measure only the transmitter's polarization along the raster's track. `empirical_raster_v0017` is v0016 with DPSS fixed at 1e-2.
- 2026-10-28: `fit_beam.py` requires pointing table v5, whose azimuth is left-handed about the boresight (v4's azimuth negated, mod 360). The mount rotation is unchanged, so the fit on v5 is the left-handed model; the az offset lands near +16 deg rather than -16. `empirical_raster_v0016` is the first product made this way.
- 2026-10-26: `build_horizon_profiles.py` gains `phase_center_offset` and `profile_at_pointing`, which move the horizon's viewpoint to the antenna's phase centre at a given pointing (memo 003's offset and sag). Nothing calls them yet; the products are unchanged.
- 2026-10-25: `fit_beam.py` fits a tilt of the elevation axle along the highline and keeps the transmitter fixed (`--geometry tilt`, the default). By default it places the antenna and transmitter at memo 002's adopted v0005 posterior means (`--positions posterior-mean`). v0012-v0014 let the transmitter shift instead, and that shift stood in for the tilt the model lacked. This needs eigsep_data branch `tx-fit-axle-tilt` until that merges.
- 2026-10-25: `fit_beam.py` picks the strongest converged spectral penalty within 1% of the best validation score, not the minimum. The minimum chose an unconverged 1e-4 fit over 1e-2 on a 0.7% difference and moved the 64-90 MHz beam by more than 100%.
- 2026-10-25: `fit_beam.py --release` (default v0005) picks the geometry release for the antenna and transmitter, and the fit keeps only raster rows whose mode-table height era is ~91m (the raster's last minutes are of unknown height in the 2026-10-18 table); the number dropped is in the product's provenance. `empirical_raster_v0014` is the first product made this way.
- 2026-10-25: `fit_beam.py` requires pointing table v4, now on main; it refused v4 because it asserted v3. The columns it reads (time, az, el, quality, fused az) are identical in v3 and v4, so a fit on the same geometry does not change.
- 2026-10-21: `build_horizon_profiles.py` places the antenna from geometry release v0005 (converged posterior) by default and records the release's uncertainty (`antenna_uncertainty`) instead of stating that there is none; the limitations name the 30 m era's shared (E, N). The pointing table v4 (`notebooks/arp/marjum-2026-07/pointing/build_table.py`) follows: heights from that horizon, common sigma memo 002's 3.5 m bound on the v0005 antenna.
- 2026-10-16: `build_dem_sw_mosaic.py` takes the version, base and tile ranges as options (defaults reproduce DEM v0003) and builds DEM v0004; added `coverage_certificate.py`, which shows that terrain outside DEM v0004 cannot change `horizon_profiles_v0004`. v0003's south edge cut the skyline; its other edges do not matter. `build_horizon_profiles.py` no longer writes the stale DEM v0002 limitation note.
- 2026-10-08: `build_known_quantities_xlsx.py` builds from geometry release v0004 on DEM v0002 (no uncertainty, GPS points placed on the UTM grid) instead of v0001 and the retired `terrain/` files it could no longer find; `--root` and `--output` let it run from a worktree.
- 2026-10-08: `fit_beam.py` takes the antenna and transmitter from geometry release v0004 and finds the campaign through `EIGSEP_CAMPAIGN_ROOT` like the other drivers here, so it can run from a worktree.
- 2026-10-08: Moved the geometry posterior v0004 drivers into `geometry/`, out of
  the campaign product directory; the published hashes still verify.
- 2026-10-08: Archived 62 superseded terrain-analysis scripts under
  `terrain-legacy/`, preserving their source hashes while reducing the
  separate terrain checkout.
- 2026-10-03: comb labels follow memo 001 (see "Comb names"): curation and
  flagging generators renamed, `build_mode_table.py` now writes `boxair_emi`
  and a per-file `transmitter` column, its science census excludes both
  combs, and consumers read the new column names (falling back to `tx_comb`
  for mode tables and `acclen_wrap_scan.jsonl` written before the rename).

- 2026-10-02: `build_known_quantities_xlsx.py` cites the living memos 002, 003 and 005
  instead of legacy MEMO-012/013 and the removed `AZIMUTH_CONVENTIONS.md`.
- 2026-10-01: added `ground_sky/`, the start of the ground-temperature and
  sky solve; its first study shows what the Marjum geometry can constrain.
- 2026-10-01: added `tcal/`, which builds and validates the first field
  temperature calibration product, `derived/tcal/v0000/`.
