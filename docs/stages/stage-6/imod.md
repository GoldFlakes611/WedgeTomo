# IMOD 5.1.12 controls and saved results

Start with [backend discovery](backends.md). Check `wedge science discover --profile imod.beadtrack` on the processing host. Each job needs the exact binaries, libraries and matching Autodocs. The [CPU installation](../../ubuntu-cpu.md) covers the base programs. A minimal reconstruction installation can lack beadtrack, alignframes, mtffilter, ctfphaseflip and the headless build of ctfplotter. Check each profile before preparing inputs. An unavailable program or build mismatch blocks that job. None of the programs ship with WedgeTomo.

## Inspect a native control

```bash
wedge science catalog --package IMOD --tool tilt --option SLICE --human
cat > tilt-draft.json <<'JSON'
{
  "format": "wedge.native-settings/1",
  "package": "IMOD",
  "build": "5.1.12",
  "tool": "tilt",
  "parameters": {
    "InputProjections": "input.mrc",
    "OutputFile": "result.mrc",
    "TILTFILE": "angles.tlt",
    "THICKNESS": 64,
    "SLICE": [12, 31, 1]
  }
}
JSON
wedge science settings tilt-draft.json
wedge science command tilt-draft.json
```

Use a new directory for these files. The Python equivalent is `backend_command.render(requests.read(path, backend_settings.Settings))` from the `wedgetomo` package. The returned `wedge.imod-invocation/1` separates program name, argv and standard input. Preserve their boundaries, repeated entries and explicit false values. Lists use JSON arrays. Inspect the transport and notes for fields whose native readers differ from the manual. Rendering runs offline. It checks the supplied values and supported interactions, leaves file-dependent checks to the engine and grants no execution rights. The project service accepts only the profiles and parameter schemas in discovery. It owns the actual files and commands.

In this build Tilt slice endpoints are zero-based with a unit step. Two density weights default to a 3:1 ratio. A Tilt GPU request needs independent GPU readiness. A parsed switch alone establishes neither scientific effect nor available hardware. For example, tiltxcorr accepts PixelSize but its pinned reader provides no corresponding calculation. Experimental and excluded cases remain visible in the catalog.

## Track beads and apply a retained local model

From the extracted source directory use a new workspace and an installed WedgeTomo environment. This CPU example creates a 31-section synthetic MRC stack with two bead surfaces, 64 training beads and eight independent probes. It omits the eighth view from fitting and application while retaining the original exposure.

```bash
work=$(mktemp -d)
echo "$work"
export WEDGE_HOME="$work/personal"
python scripts/stage6/imod_example.py "$work/demo"
cd "$work/demo"
wedge science preview project fit-request.json --human
fit=$(python -c 'import json; print(json.load(open("fit.json"))["publication"])')
applied=$(python -c 'import json; print(json.load(open("apply.json"))["publication"])')
wedge science native-result project "$fit" beads-local imod.beadtrack --audit > checked-fit.json
wedge science native-result project "$applied" beads-local imod.bead-reconstruct --audit > checked-volume.json
```

To run just the preparation, supply `--prepare-only` with a fresh destination. Then from that directory run `wedge science recipe project fit-request.json > fit-recipe.json` and `wedge science replay project fit-recipe.json > fit.json`. Check the state before reading the publication ID. A replay creates a new batch. Keep its ID for status, cancellation or retry. The full example also writes an apply request pinned to the **fit publication**, both recipes, both typed reports and the independent probe coordinates.

- `imod.beadtrack` takes the `series` pin of an unaligned, unweighted stack. Specify a zero-based seed section and flat alternating detector X,Y pairs in pixels with first pixel center at (0.5, 0.5). Preserve contour order on any additional adjacent sections. The example supplies seeds at section 15. Beadtrack finds positions, then tiltalign solves the geometry. Local tracking divides the search into regions. The separate `local` setting retains a spatially varying alignment. Inspect the grid and individual cells before reuse.
- In `report.qc`, coverage divides observed tracks by training markers times participating sections. Check `missing`, `per_section`, global fit point count, mean and standard deviation of residual lengths in nm, robust weighted values where available and local residuals by cell. Counts exclude deliberately omitted sections. The example's local fit retained 1,913 of 1,920 observations. Its held-out RMS was 0.188 px. Ignoring the local model raised this to about 0.80 px. A fit residual alone does not measure absolute accuracy.
- `imod.bead-reconstruct` accepts the original grid, selection and stored solution, with even `thickness_px` from 32 through 512. Newstack applies the retained global transform. Tilt applies the local corrections when present. Neither step estimates a new alignment. The report identifies applied and excluded sections, source, model, dimensions and native pixel hashes. Preserve the native volume order Y,−Z,X in array indexing. Use the separate `imod.tilt` service for an eligible conventional alignment and a published canonical map.

## Select another profile

Use `wedge science schemas` for typed fields. Follow the [request and replay procedure](backends.md#try-a-native-imod-cpu-reconstruction). For each of the four optical and motion rows set `parameters.operation` to the part following `imod.`. Retain the recorded acquisition values. Exposure is in e⁻/Å², defocus in nm, sampling in Å/pixel and angles in degrees.

| Profile | Inputs, products and limitations |
|---|---|
| `imod.alignframes` | Pin `movies` and name one `movie_id`. Use a float32 MRC movie at detector sampling with a previously oriented multiplicative gain when declared. Match each frame dose and prior dose for weighting. Inspect native sums, trajectory lengths and pairwise residuals in px. Dark, defect, EER and MDOC file controls were exercised separately outside this project profile. |
| `imod.ctfplotter` | Pin `series` to a complete unaligned stack. Supply expected defocus and matching optics. The headless program saves fitted values without changing input pixels. Inspect the per-view estimates and maximum spectral fit error across iterations including initialization. A scan can fall back to different settings with a successful process exit. The service rejects this result. |
| `imod.ctfphaseflip` | Use a complete `series`, matching calibration and explicit per-section defocus. Supply both axes and angle together for astigmatism. Per-view phase entries must be positive when provided. Inspect the strip and interpolation widths in pixels. Flat corrections have an independent Fourier comparison. Tilted strips have a direct engine comparison. |
| `imod.mtffilter` | Use a complete `series`. Supply prior and exposure per section in stack order, preserving acquisition chronology. Check the reported Nyquist amplitude weights. The adapter refuses truncated radial tables that can leave the horizontal Nyquist column unfiltered. |
| `imod.bead`, `imod.patch` | Use the [existing geometry profiles](../stage-4/geometry.md) for conventional fits. Patch positions, residuals, transformations and ordered views remain tied to the stack. |
| `imod.tilt`, `imod.tilt-gpu` | Use an eligible alignment and explicit reconstruction settings. GPU fallback is fatal. The measured qualification below applies to a specific preparation. |

For the six native-result profiles the project retains the original pixels and exposure history. A JSON report and ZIP of native products, controls and logs accompany the revision. The compact record is available with `native_results.inspect(root, revision, series, profile)`. Use `audit=True` to check the archive as well. Compare `included` (input selection), `processed` (actual participants) and `sections` (original order). Look up `input_revision`, `inputs`, `commands` and `contents` when tracing the source. Preserve the archive when transferring to another project. A metadata-only transfer can lack the files needed to apply a result. A saved native product never silently replaces the input stack or changes its correction state.

Each new CPU profile requests one worker and 1,536 MiB host memory. Each input grid has 2–512 planes, at most 4,096 pixels per side and at most 2²⁷ samples. The bead volume has the same sample limit. Check preview for peak scratch, retained bytes, separate browsing copies and shared inputs before running. The service stages private copies to isolate native writers. Finish or cancel an existing batch before retrying under memory or disk pressure.

## Measured CPU and GPU limits

The bounded repeat used 54 centered 512² L1T1 windows from EMPIAR-11198 at 4.265 Å/px on one RTX 2080. All three ramps used the same unweighted Warp sums and saved global AreTomo3 fit. Each comparison covered all 33,554,432 voxels. Peak absolute difference divided by CPU peak had to be at most 0.001, RMS at most 0.0002 on the same scale. The source taper was 32 px throughout.

| Target preparation | Peak | RMS | Result |
|---|---:|---:|---|
| Full bandwidth, 32 px taper | 0.002414 | 0.000336 | Failed |
| Order-16 binomial, 32 px taper | 0.001431 | 0.000105 | Failed |
| Order-16 binomial, 64 px taper | 0.000978 | 0.000100 | Passed |

Only the explicitly reduced-bandwidth case supports this measured GPU comparison. Choose the CPU path when retaining full bandwidth. The filter is a separate operation and changes the signal. Endpoint and interpolation precision tests showed sensitivity, especially at the final X column. The remaining cause is uncertain. The measured series supplies no absolute hand, resolution or alignment ground truth. The [earlier qualification](../stage-4/qualification.md) and [backend guide](backends.md) give the workflow context.
