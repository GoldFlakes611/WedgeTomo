# Detector inspection and count export

Run this check offline with WedgeTomo 0.5.0. It creates no project revision and authorizes no motion, tilt assignment or reconstruction. Keep the input, acquisition metadata, request and report together. For Stage 4 intake use the [previous contract](../stage-4/intake.md).

## Inspect a source

Use Python 3.12 with the pinned detector extra for TIFF and EER. The source paths in the request are relative to its directory or an explicit asset root. Supply the exact SHA-256 of each file. The commands below use a request called movie.json and a directory called originals.

~~~bash
wedge detector schema
wedge detector preview movie.json --assets originals
wedge detector inspect movie.json --assets originals --progress
~~~

Use `wedgetomo.detector.load(path)`, then `preview(request, assets)` or `inspect(request, assets)` in Python. Progress goes to stderr in the CLI. Preview reads headers and any supplied MDOC. Only a completed inspection verifies all bytes, including excluded sections and skipped frames. The optional Python observer receives a zero-based plane or group index, first stored row and a read-only band. Consume it immediately. Discard observations if inspection fails.

## Interpretation

* Use `wedge.detector/1`. The roles are movie, views, volume, counts, gain and events. MRC2014 supports modes 0 signed, 1, 2, 6 and 12 in either byte order. Retain the mapping from columns, rows and sections to physical XYZ, grid, starts, origin and SerialEM extension. Do not treat movie time or tilt sections as depth. TIFF supports unsigned 8- and 16-bit strip images in classic or BigTIFF, uncompressed or LZW. Gain TIFF uses float32. Preserve stored rows and columns. Digest each decoded plane in little-endian order.
* Match MDOC movie basenames and frame counts separately from the projected image grid. On stacks check the original file, mode, sampling, dimensions, reported pixel statistics and available section tilts. A supplied view ledger binds each section to its digest and ID. Include excluded exposures in acquisition order. The join checks the combined recorded and supplied prior doses against all known earlier exposures. A shortfall blocks a supplied ledger. Without a supplied ledger, inspect the original recorded values and the warning in `limits`. A per-section `dose_status` describes frame sums only.
* For explicit calibration use the referenced float gain, transpose first, then flip X and Y as declared. Verify its oriented float32 digest. Divide the reference by its mean only for mean-one normalization, then apply the specified multiply or divide operation. This produces separate binary64 measurements. Do not apply gain twice. Nonpositive references and reported untreated defects block calibration. Unknown defect history limits interpretation.
* Use Falcon 4 compression 65001 with an explicit grouping rule. Frame intervals include the start and exclude the stop. Fixed grouping retains a partial tail or requires exact divisibility. Balanced grouping takes a count of groups or maximum frames per group. Exposure grouping closes after crossing the target with whole frames. Supply a dose for every original frame, explicitly choose uniform header or nominal allocation, or leave the allocation unknown. Distinguish total detector electrons, header e⁻/pixel and nominal e⁻/Å².

## L1T1 gain in stored TIFF coordinates

For the **original** EMPIAR-11198 L1T1 TIFF movies, transpose the float32 MRC gain, reverse both axes and multiply without normalization. Set `transpose`, `flip_x` and `flip_y` to `true`. The raw detector pitch is 4.265 Å/px. Preserve the separate 4.2517 Å/px in the gain header.

Use zero-based coordinates with X increasing by column and Y increasing by stored row. If `G` is the gain array as stored, pixel `(x, y)` in the 3710 × 3838 movie uses `G[3709 - x, 3837 - y]`. The acquisition notes report a 270° clockwise rotation. Applying that rotation directly to the array gives `G[x, 3837 - y]`. That operation passed the reader arithmetic check but pairs the wrong detector columns in these TIFFs. The [measured flat-field control](../stage-4/warp.md#interpreting-the-measurements) identified both reversals.

The [mixed example](../stage-4/mixed.md#follow-a-projection) already orients the reference before cropping and rotating it with the images. Leave all three switches off for its prepared 512-square gain. Check the oriented digest in the same frame as the supplied images. Other detectors need their own calibration evidence.

## Optional EER output

~~~bash
wedge detector preview movie.json --assets originals --output counts.mrc
wedge detector render movie.json --assets originals --output counts.mrc --progress
~~~

Choose a new destination on a local Linux filesystem supporting anonymous files. The MRC mode 6 output is uncalibrated even when the report includes separate gain measurements. Factors 1, 2 and 4 divide the specimen sampling by the factor. The first subpixel center is offset by −(factor−1)/(2 factor) native pixels relative to the first detector center on each axis. Keep the JSON report for grouping, timestamps, doses and skipped intervals.

Preview reports shared source bytes, temporary addresses, staged and retained output, reserve and shortfall. Staged bytes become retained bytes once. Use inspection without output to avoid large count stacks. Anonymous scratch covers at most one event group. Set WEDGE_RESERVE_MIB and WEDGE_MEMORY_RESERVE_MIB for local disk and RAM headroom. Cancel with Ctrl+C or the Python cancelled callback. A retry rereads the original inputs.

## Try a three-frame movie

Run this block once in a fresh directory with the installed package. It creates a synthetic 5 × 7 detector with 1.25 Å square pixels. Each new frame adds 100 to every sample. The request gives the frame doses in acquisition order.

~~~bash
python - <<'PY'
import hashlib, json
from pathlib import Path
import mrcfile
import numpy as np

path = Path("movie.mrc")
z, y, x = np.indices((3, 5, 7))
with mrcfile.new(path) as movie:
    movie.set_data((100*z + 10*y + x).astype("int16"))
    movie.set_image_stack()
    movie.voxel_size = (1.25, 1.25, 1.0)
request = {
    "format": "wedge.detector/1", "encoding": "mrc2014",
    "file": {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    "role": "movie", "frames": 3, "frame_doses_e_A2": [0.25, 0.5, 0.125],
}
with open("movie.json", "x") as out:
    json.dump(request, out)
PY
wedge detector preview movie.json
wedge detector inspect movie.json --progress > report.json
python - <<'PY'
import json
with open("report.json") as src:
    report = json.load(src)
print(report["limits"])
assert [p["mean"] for p in report["planes"]] == [23, 123, 223]
assert report["planes"][2]["maximum"] == 246
PY
~~~

Expect three progress records, 35 samples per frame and no rendered file. Inspect the reported limits before using real data. The frame doses sum to 0.875 e⁻/Å². No tilt identity, gain treatment or motion history is established. To inspect an existing movie, create a separate request with the actual file digest and frame count. Omit the dose array when it is unknown.
