# Measured CPU processing

These commands process the verified TS_1 preparation from EMPIAR-10491. They require either a prepared series directory or the previously imported TS_1 global alignment and its assets. The public transfer archive excludes the experimental files. For a small runnable exercise use the [synthetic import tutorial](imports.md) or the [two-engine P1 calibration](jobs.md#p1-synthetic-cpu-calibration).

## Check the installation and input

```bash
wedge doctor --measured
wedge compatibility --json
wedge project create Project
cd Project
wedge job import --type tilt-series --input ../Data/TS_1 --check
wedge job import --type tilt-series --input ../Data/TS_1
wedge compatibility --input Import/job001 --operation align
wedge job align --input Import/job001 --backend imod --check --json
```

Read the doctor report. Require `versions_match` to be true and inspect each resolved program and binary hash. Use an absolute IMOD_DIR for the 5.1.12 installation and a CPU build of RELION 5.1.1 with BASE double on PATH. IMOD's VERSION file and the program help or version lines are checked. Tilt, Newstack, TilTXCorr, Xftoxg, Model2point and Xfproduct may print only Usage. Those rely on the installation marker and an exact program identity. A matching version alone cannot establish numerical support. Repeat the integration checks on a new installation.

If RELION is a symlink to a versioned binary, Wedge records the absolute lookup name in `discovered_as` and the resolved target in `path`. It probes, hashes and runs that same target. Offline comparison checks the saved identities and original invocation without opening any old executable path.

A check reads the source, project, settings and environment without launching a backend or allocating a job. `--json` includes the exact native argument templates, expected outputs and stdin filenames. Native launch checks the executable identities again. Wedge runs the jobs synchronously with one CPU worker and a 120-second timeout by default. On slow emulation append `--timeout-s 1800` to every processing job. The timeout bounds processing in the active attempt. Import inspection and final publication take additional time.

## Fit once and branch

Continue in the new project after the checks above.

```bash
wedge job align --input Import/job001 --backend imod
wedge compatibility --input AlignTiltSeries/job002 --operation reconstruct
wedge job reconstruct --input AlignTiltSeries/job002 --backend imod
wedge job reconstruct --input 2 --backend relion
wedge job list
wedge job info 2 --json
wedge compare . 3 4
```

The final command runs without either external application. It accepts a job number, folder, JOB@N or revision ID in IMOD then RELION order. It checks a single exact parent revision, the ordered image identities, every retained dependency, command transcripts and saved native files. It repeats the signed residual and reslicing checks for a Wedge fit and both full-grid predictions. An imported alignment retains its declared external fit. No alignment program runs during comparison.

For a successful first attempt, inspect `AlignTiltSeries/job002/attempt-001/outputs/geometry.json` and `aligned.mrc`. Each `ReconstructTomograms/jobNNN/attempt-001/outputs` directory includes `volume.mrc` in the common frame, the native volume, control files and `density.json`. Preserve the full project and its managed objects. Editing an exported copy does not revise a result. See [job management](jobs.md) for recovery, reruns and additional branches.

| Operation | Qualified settings | Restrictions |
|---|---|---|
| IMOD alignment | `--method patch-tracking --binning 1 --patch-size-px 100 --patches-x 6 --patches-y 4` | TS_1 prepared/1 only. Fixed 41 MDOC tilts. One rotation and individual translations. No local warps or additional resampling. |
| IMOD Tilt | `--method weighted-back-projection --thickness-px 78` | TS_1 global/1 or TS_1 external/1. Interval weighting with radial cutoff 0.35 and Gaussian width 0.035. |
| RELION tomography | `--method unweighted-back-projection --thickness-px 78` | Same two aligned inputs. Real-space no-weight path. All measured CTF values and prior exposures are required for reader input. |

The settings in the table are defaults and the only tested choices. Both reconstructions use the identical 41 aligned planes with no exclusions. CTF correction and dose weighting are disabled. Requesting either fails. No general raw motion, CTF estimation, selection-based reconstruction, local alignment or GPU route is qualified. Other measured records retain their separate [catalog](catalog.md) eligibility. P1 keeps its independent fiducial and 64-pixel calibration settings.

## Two starting records

**Before alignment.** The local research checkout includes the original CPU preprocessing records. From its root, with a new Data directory, construct the portable bundle as follows.

```bash
mkdir Data
python scripts/prepare_ts1.py --raw real_data/10491_TIFF \
  --prepared evidence/real-data/10491/work \
  --controls evidence/real-data/10491 Data/TS_1
```

The command checks the original TIFFs, gain, MDOC, motion evidence, stack and optics and copies the relevant files. It computes no motion or alignment. Expect 41 three-frame movies and manifest SHA-256 `61b297eb2098a09880ff3a26fb8432ec9c1724050194b307c1509bf5b479dfff`. The fixed calibration is 0.7894 Å/pixel. The prior pipeline used IMOD's TIFF row reversal with gain operation 6, frame alignment at binning 4, output binning 6 at 4.7364 Å/pixel and a centered low-pass resampling and normalization to 454 × 324 at 10 Å/pixel. This is completed preprocessing. Its original evidence remains separate. The record excludes published alignment shifts, fitted geometry and specimen density.

Optics, pre-exposures and CTF estimates come from [Alister Burt, 2024](https://doi.org/10.5281/zenodo.11398168), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bridge retains the relevant fields and their table identities, converts defocus to Å and uses the measured movie names to associate rows. The original MDOC supplies the actual fixed tilt angles. A prior of zero is a value only when supported by evidence.

**After external alignment.** To skip the fit, use the original measured v1 record and the files it references. For this example set REPO to the absolute root of the local research checkout before entering a different, new project.

```bash
wedge project create External
cd External
wedge job import --type alignment --input "$REPO/evidence/stage-2/A1/TS_1.json" --assets "$REPO"
wedge job reconstruct --input Import/job001 --backend relion
wedge job reconstruct --input 1 --backend imod
wedge compare . 3 2
wedge job extract-volume --input 1 --index 0
```

The last operation copies a previously attached volume. The preceding reader jobs compute new volumes from the imported pixels. A second alignment is refused. To use external data on a new host, transfer every referenced input privately and preserve the relative layout, or move a sealed project backup with its managed files.

Native eligibility for the two starting records uses the normalized typed record including its file digests. The external identity is `fffcc940388f1eb31d5d60513b7c553dc91ca596a29f11afa809837e2503af25`. This can differ from the SHA-256 of the original JSON bytes. Neither a matching series name nor a matching array size confers eligibility. The project-generated alignment is qualified by a new fit, its complete native evidence, numerical checks and parent pins. Wedge also requires the current `wedge.measured-processing/4` verification marker for generated alignments and volumes. Earlier development results stay readable. Recompute them from the verified preparation before reuse.

## Interpretation

IMOD tracks 24 patches in all 41 sections. The global fixed-tilt solve starts at the MDOC estimate of −93.5° from +Y. Wedge checks 984 signed residuals and the composition of fine after coarse. It reslices the original prepared pixels once with the combined transform, zero fill and an 8-pixel taper. Wedge checks every pixel in the interior beyond the 14-pixel input border and the unambiguous exterior fill. The transition band uses the complete direct control comparison during Mac qualification. Wedge also checks the printed weights, residuals, plane fit, image headers, output labels and counts. Only a subset of individual weights is available. Wedge checks whether the RMS objective with raw weights and the mean residual with square-root weights can come from a common weight vector. This is a necessary bound. It cannot recover unprinted weights. A separate binary model check verifies the initial and optimal unweighted residuals. If Newstack prints an absolute transform path, Wedge records it solely to check the original report after relocation. The original optics stay in the parent. The aligned record rotates the astigmatism angle by the measured forward rotation modulo 180°. No second transform is passed to either reader.

Both outputs have 348 × 474 × 78 samples at 10 Å/pixel. The numerical frame is right-handed XYZ with positive column, row and depth. The physical origin is the center at indices (173.5, 236.5, 38.5). The unshifted canonical MRC header has zero starts and origin. IMOD's native perpendicular output has depth on its row axis with a −390 Å header offset. The conversion transposes the row and section axes and reverses depth. RELION uses XYZ offsets of 0.5 and detector shifts of −5 Å. Its native ZYX indices already match the intended sample centers. The reader's −1 hand value is required with CTF disabled. Both physical hand and defocus-gradient hand remain unknown.

At tilt θ, detector coordinates relative to the center are (x cos θ + z sin θ, y). The independent double-precision predictions check all 12,866,256 voxels per reader, including partial visibility and edge fill. Maximum absolute error limits for this signal are 0.004 for IMOD and 0.00002 for RELION. Filtering and normalization differ. Compare each reconstruction with its prediction in the common frame. There is no post hoc shift, scaling or fit. These checks do not establish resolution, absolute specimen geometry or biological hand.

## Implementation entry points

`adapters.py` binds each operation to versioned capabilities and ordered native steps. `recipes.py` checks scientific parameters. `adapter_io.py` stages and seals files and captures process evidence. `measured_alignment.py` and `patches.py` import and validate the IMOD solution as a measured Series. `measured_readers.py` exports the same Series to each engine, interprets its native layout and calls `measured_density.py`. `measured_comparison.py` reopens published results. The transformation and numerical functions operate without a server or project database.
