# Importing measured data and external results

Use `wedge job import --input PATH --dry-run` before creating a job. Use `--json` for the full file list, hashes, settings and output eligibility. An import retains private managed copies. Add `--track-source` to audit the original paths during project inspection. Preserve an external backup of the originals. To prevent a changed manifest from being accepted on the first read, pass its expected lowercase SHA-256 with `--sha256`. Each saved request pins the original. For a deliberate change, create a new import using `--previous JOB --reason TEXT`.

## Small exercise with no external software

Run from the package root after installation. The generator writes a synthetic four-view series in section order v04, v02, v01, v03. The first two nominal tilts are both −23°. Each movie has two frames. Summation with an identity gain, zero shifts and reversed rows produces a right-handed numerical test stack. Separate tiny alignment and volume records exercise association and extraction only.

```bash
D=$(mktemp -d)
export WEDGE_HOME="$D/personal"
python scripts/miniature.py "$D/files"
wedge project create "$D/project"
cd "$D/project"
wedge job import --input ../files/raw --dry-run
wedge job import --input ../files/raw --type acquisition --track-source
wedge job import --input ../files/prepared.json --type tilt-series --acquisition 1
wedge job import --input ../files/aligned --type alignment
wedge job extract-volume --input Import/job003 --index 1
wedge job import --input ../files/reference.mrc --type reference
wedge job import --input ../files/soft.mrc --type mask --reference 5
wedge job link --input 4 --reference 5 --mask 6 --check
wedge job link --input 4 --reference 5 --mask 6
wedge job list
wedge job info 2 --json
wedge compatibility --input 4
```

Expect 7 successful jobs. Job 2 pins acquisition 1. Job 4 copies branch1.mrc exactly and never invokes a reconstruction. Job 7 tests a 5 × 4 × 3 XYZ grid against a 9 × 7 × 4 volume, both at 2.5 Å/voxel. It records an association. Swapping the reference and mask or changing the reference revision fails.

## Supported input contracts

| Category | What can enter this version |
|---|---|
| Raw acquisition | A single SerialEM MDOC with one flat TIFF directory, plus an optional separate gain. Use `--type acquisition`. |
| Corrected images | As evidence and explicitly described pixels in a measured v1 series. Standalone motion packages are unverified. |
| Tilt series | [wedge.measured/1](measured.md) JSON and all associated files. No standalone angle join by sorting. The original P1 import remains a separate calibration command. |
| CTF | Optional per-image values, units and evidence in measured v1. Standalone CTF tables, correction and refinement are unverified. |
| Alignment | Measured v1 with global fixed-tilt rigid transforms applied once to the stack. A fit without application remains a tilt series. Raw vendor project directories, local warps and arbitrary STAR/XF pairs are unsupported. |
| Tomograms | Associated with measured v1 or explicit `--type tomogram` MRC2014 density. Missing projections or half-set evidence prevent reconstruction and refinement. |
| References and masks | Explicit `reference` or `mask` MRC2014 imports. Each mask requires a reference revision. Half-map relationships and template searching are unverified. |
| Particles, refinement and external projects | No standalone particle, pose, trajectory, half-set, optimization set or project parser in Phase A. Export a supported measured record or volume and its native evidence. |
| Project backups | Use `wedge project restore SNAPSHOT NEW_DIRECTORY` for Wedge backups. Register the new project separately if desired. |

### SerialEM MDOC and TIFF

The supported `wedge.serialem-mdoc/1` layout names the file `SERIES.mrc.mdoc` and uses SerialEM's [ZValue metadata format](https://bio3d.colorado.edu/SerialEM/hlp/html/about_formats.htm). Wedge recognizes the format by fields and titles. A missing instrument application version stays unknown. It checks a single unbinned camera, no montage and no diffraction. Use a directory with one MDOC at the top or under metadata, a frames subdirectory, and optional gain/gain_ref.mrc or gain_ref.mrc. Select a specific MDOC, `--movies DIR` and `--gain FILE` for other layouts. Duplicate automatic candidates require an explicit selection. The ImageFile field identifies the series in the MDOC. This raw path requires the original movies.

Require an ImageFile basename matching the MDOC, ImageSize in XY, supported DataMode, a SerialEM title and the single-axis title with binning 1. PixelSpacing is in Å/pixel. Consistent section values may supply a missing global value. If entirely absent, provide `--angpix` from documented evidence. Voltage in kV can be unknown. The title gives the estimated IMOD axis in degrees from +Y. Where present in this conventional profile, RotationAngle is relative to X and must agree after subtracting 90° to within 0.051° for title rounding. An unsupported field or section is a reason to inspect the source before extending the reader. The [parser](../src/wedgetomo/mdoc.py) lists accepted optional keys.

Each section requires TiltAngle in degrees, Binning 1, SubFramePath, NumSubFrames and a distinct DateTime. Use English month abbreviations and day-month-year plus local time, with years 2000–2069. No time zone is inferred. Wedge uses the exact movie basename in the specified directory, rejects extra TIFFs, and derives one-based acquisition order from timestamps. Z values are dense from zero and define the recorded section order. Repeated angles are allowed. View IDs in this MDOC profile use v followed by the acquisition rank padded to at least two digits. Repeated movie names or bytes are rejected. For the TS_1 naming pattern the rank and rounded angle embedded in the filename must also agree.

When CameraIndex is present it must be nonnegative and consistent across all sections and with a camera in the title. The index may be absent when unspecified throughout. For recorded positive doses, each chronological prior must cover at least the preceding prior and exposure. If the MDOC omits the priors, a measured record may provide them. Between any two known prior values, the increase must cover all recorded exposures, including the first and any with a missing prior. The first known prior must cover the exposures before it. Extra intervening exposure is possible. Relative rounding tolerance is 1e−5 on the exposure increment. The same tolerance applies to a dose per frame multiplied by the recorded frame count.

The acquisition preview counts selected views with a known dose during the exposure (`exposure_dose_records`) and views with a known cumulative dose before it (`prior_dose_records`). A documented zero prior for the first positive exposure counts as known. A missing prior stays unknown. The existing JSON field `dose_records` retains its original meaning and equals `prior_dose_records`. Prepared series that record only prior doses show only the prior count.

TIFF files are single-channel uint8 grayscale, uncompressed or LZW strips with default orientation, matching the detector grid. Each page must store exactly one unsigned 8-bit sample per pixel, contiguous planes, standard bit order and no predictor. The tested Pillow 12.3.0 reader accepts classic TIFF in both byte orders and little-endian BigTIFF. It rejects big-endian BigTIFF before publication. Only directories with a finite page chain, unique tags and disjoint metadata and strip regions are supported. Require one strip per row block and exact byte counts for uncompressed strips. Every frame is decoded. If TIFF resolution tags are present, both axes must agree. Physical resolution in pixels/inch or pixels/cm must agree with the MDOC or explicitly supplied sampling to relative tolerance 1e−6 for header rounding. Unitless ratios must be square. Missing resolution tags supply no calibration. The optional gain is a positive finite float32 MRC2014 detector plane on the same XY grid, standard axes and zero starts and origin. The detector gain's header spacing is independent of specimen sampling. No gain or orientation change occurs on import. Dose fields that are zero for all exposures are treated as unknown. The original bytes retain those zeros. A microscope defocus readout in µm stays distinct from an estimated CTF. The raw revision is usable for inspection and association. There is no general raw motion job.

### Measured series and external alignment

Supply a single JSON record or a directory containing series.json. Asset paths use the record's parent unless an explicit `--assets ROOT` is given. Wedge verifies every file's digest and the exact stack grid and per-plane digest. An attached SerialEM MDOC requires the original filename and must agree with the measured series, section identities and known prior doses. Its movies and any declared gain undergo the same decoder and grid checks as a raw acquisition. Associations check the pinned IDs, doses and hashes independently of sidecar parsing. Opaque metadata outside the supported layouts is retained by digest only and cannot establish processing eligibility. All attached volumes undergo the standalone volume checks, with header sampling required. The same version and extra-field limits apply to the measured stack. An attached global .xf file must match the six declared coefficients in each section's input-to-output transform. For imported associations `--acquisition JOB` checks raw metadata, camera grid, sampling, voltage, axis, section, acquisition, movie digest, name, frame count, nominal tilt and any applied gain against a pinned raw import. A successful measured import alone establishes no native processing qualification. Check the intended downstream operation separately. See the [CPU adapter guide](adapters.md) for the two eligible TS_1 starting records.

### MRC volumes

Use the [CCP-EM MRC2014](https://www.ccpem.ac.uk/mrc-format/mrc2014/) 20140 or 20141 layout. The supported grid has one finite nonconstant real float32 volume, little endian, XYZ map axes, 90° cell angles, zero starts and origin, no extended header or nonstandard extra fields, positive dimensions larger than one, and cell counts equal to dimensions. The largest and smallest header pitches must first agree to relative tolerance 1e−6 for float32 header rounding. Compare each axis separately to any supplied pitch. Provide `--angpix` when all three cell lengths are zero. Supplying it with a known sampling confirms that value and cannot change the interpretation. Coordinates use a centered right-handed numerical grid with positive X, Y and Z along columns, rows and sections. These declarations cannot determine specimen hand. Verify the generating software's convention before interpreting an external map.

Reopening original historical records retains their recorded verdicts. A measured import validated under the current rules carries the sealed marker `wedge.measured-intake/3`. Earlier development records without this marker remain readable. Re-import their original evidence before using them for new processing. A new import with `--previous` can preserve the old revision in the correction history. This restriction leaves accepted P1 jobs unchanged. Extraction and linkage recheck the managed inputs against the current map rules and the stored grid, even for an earlier import.

Masks must span changing values within [0,1]. Only exact zeros and ones are binary. Other valid values are soft weights. The full mask and reference grids must match and the selected reference must be the exact revision linked on import. A larger volume may contain a smaller reference at the same grid pitch and orientation. No thresholding, shifts, binning, interpolation, handedness correction or fitting is performed. Mismatched inputs require a separate documented and authorized conversion with independently checked evidence. Wedge does not silently change the pixels.
