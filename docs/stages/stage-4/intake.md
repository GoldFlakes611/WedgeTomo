# Start from existing pixels

Choose a stage deliberately. WedgeTomo does not infer whether an MRC file is a movie, a set of projections or a reconstructed volume from its extension or dimensions. Every input has a UTF-8 **wedge.intake/1** document. The original ledger, original files, checksums, published products and later processing steps stay linked. A project upgrade is required for new scientific results. Follow the [backup and migration guide](metadata.md) first.

## Reproduce the examples

Use a new output directory, CPython 3.12 on the qualified Ubuntu host and the tested constraints. The example's default run needs only the main package. The detector extra supplies TIFF and EER decoding. Native CPU reconstruction requires the [qualified IMOD installation](baseline.md) with IMOD_DIR set. The optional CPU proof below also uses the earlier RELION CPU engine.

~~~bash
python -m pip install -c requirements-tested.txt '.[detectors]'
python -m pip check
python scripts/stage4/intake_demo.py /tmp/entries --detectors
python scripts/demo.py /tmp/proof
python scripts/stage4/intake_demo.py /tmp/complete --cpu-proof /tmp/proof --detectors
~~~

The second intake example also reconstructs a controlled 31-view calibration twice. A padded detector grid with independently specified integer displacements and its already aligned counterpart must produce identical selected projections and tomograms. Check **summary.json**, the saved requests, **fitted-metadata.json** and **resampled-metadata.json**. Each path locates all twelve landmarks and checks the hand of four withheld points without registration. The calibration contains synthetic data. Neither command needs experimental images. The CLI example stores a sibling backup and reopens both types of volume after relocation.

## Publish one acquisition

Generate the machine-readable specification and inspect the examples under **assets/**. The following uses an independent project and the movie example created above.

~~~bash
wedge intake schema > /tmp/wedge-intake-schema.json
wedge project create /tmp/my-project
FILE=/tmp/entries/assets/mrc/mrc.json
wedge intake preview /tmp/my-project "$FILE" > /tmp/intake-preview.json
TOKEN=$(python -c 'import json; print(json.load(open("/tmp/intake-preview.json"))["receipt"])')
wedge intake execute /tmp/my-project "$FILE" --expect "$TOKEN" > /tmp/intake-result.json
wedge metadata project /tmp/my-project
~~~

Files have a relative **path** and a lowercase hexadecimal SHA-256 over the complete file. The base directory defaults to the document's parent. Supply **--assets DIR** to both commands to select a separate base. Preview reads the ledger, checksums, installation and image layout without creating a job. The receipt binds these inputs and project identity. **--save** on execute creates a job for later execution. WedgeTomo stages private copies. Changes in sources or dependencies invalidate the plan. EER frame decoding and the detector histogram checks complete during execution. A failed attempt publishes no image or snapshot.

Python uses **wedgetomo.intake.preview(project, file, assets=...)** and **intake.ingest(project, file, expected=..., assets=..., save=False)** with pathlib paths. Supply the returned revision to a new [processing request](services.md). Every downstream task uses its own pinned revision. The JSON in **/tmp/entries/mrc-integrate.json** pins the example project, so replace its revision when working in another project.

## Conventions and profiles

Set **format**, **series** and **source**. Each series source has the physical pixel pitch in Å, its basis in **sampling_note**, the nominal acquisition axis, optics, XY dimensions and a view ledger. A view has a unique ID, zero-based stored section and one-based acquisition rank. Use a dense permutation starting at one. Give the measured tilt in degrees, optionally the acquisition timestamp, prior dose and exposure in electrons/Å². Supply null for unknown doses and for an included view's exclusion reason. An excluded row keeps its dose and exposure identity. Projection order follows the declared sections after exclusions. Equal angles do not identify the same exposure.

| source.kind | Evidence required | Processing boundary |
|---|---|---|
| movies | Each view names one MRC2014 or TIFF movie, file digest, frame count and dose history. Supply a verified gain for static integration. | **wedge.integrate** produces one unweighted sum per exposure. |
| eer | Falcon 4 EER v1 detector movie and grouping, with separate sampling, exposure and allocation declarations. | Detector counts only. No angle, gain or alignment inferred. |
| views | An ordered list of corrected float32 images with a file and plane digest for every ID. | **wedge.stack** assembles the included views. |
| unaligned | Corrected stack and complete section-to-ID ledger with plane digests. | Enter at alignment. Preview the producer's requirements before dispatch. |
| fitted | Exact unresampled stack, its digest repeated in **source_sha256**, producer, target dimensions and global maps for every ID. | **wedge.resample** applies a fit once. **imod.tilt** can also consume it directly. |
| resampled | Stored aligned float32 stack, fixed aligned Y axis, angle ledger, producer and section digests. | Reconstruct directly. No original transforms are available for reverse mapping. |
| volume | MRC2014 map, XYZ dimensions, pitch, axes, origin and optional projection linkage. | Inspect, export or transfer. A standalone map cannot supply alignment or original pixels. |

**Image stacks.** Use mode 2 little-endian float32 MRC2014 image stacks with an orthogonal XYZ grid, zero starts and origin, ispg 0, mz 1, no extended header and matching sampling. A plane digest covers just the contiguous little-endian samples in increasing stored row, then column order. For **views**, **unaligned**, **fitted** and **resampled**, declare motion-corrected unweighted projections with no prior CTF correction. State how they were prepared and whether gain was applied. Unavailable historical settings remain gaps.

**Movies.** Set encoding to **mrc2014-f32** or **tiff-lzw-u16**. TIFF is little-endian TIFF or BigTIFF, strip-based, grayscale, orientation 1, optional horizontal predictor. The latter needs tifffile 2026.12.12 and imagecodecs 2026.11.11. Each movie has ordered frame indices from zero. Supply per-frame doses or an explicit uniform dose for a known exposure. For calibration, first transpose the positive float32 gain if declared, then reverse columns for flip_x and rows for flip_y. Supply the plane digest of this oriented gain as **oriented_sha256**. Apply **multiply** or **divide** to every frame before summing. Integer area binning sums complete squares starting at pixel zero, without cropping or motion correction. Values outside representable float32 are rejected. The unfiltered exposure record survives assembly.

**EER.** The qualified **falcon4-65001-native** encoding is single-strip little-endian BigTIFF, 4096², seven-bit empty runs, two subpixel bits per axis and orientation tag 2. Keep the stored detector raster. Require contiguous frame IDs, monotone times, verified skip symbols, terminal coverage, zero padding and per-frame event density consistent with metadata. Write an unscaled mode 6 uint16 MRC count stack and preserve half-open groups including the tail. **allocation** can be **none** or **uniform-header**. The latter explicitly apportions the header's total e/pixel divided by the squared pitch according to each group's fraction of the frames. Keep the catalogue's nominal exposure, header value, individual frame tags and observed counts distinct. For the detector-only 13353 sample, 1,148 frames in groups of 40 give 28 full groups and a group of 28. The deposited gain does not match the named calibration. No gain or super-resolution rendering is supported by this profile.

**Global alignment.** Use a centered, forward, orientation-preserving rigid transformation in pixels from source to aligned detector. Pixel centers have zero-based coordinates. Subtract the source midpoint, rotate, translate by the stated XY displacement and add the target midpoint. The midpoint on either axis is (size − 1)/2. WedgeTomo samples through the inverse with bilinear weights and zero extension. A forward-only local field cannot be silently converted to this profile. The original data survive in the fitted result.

**Fixed CPU reconstruction.** The IMOD 5.1.12 CPU profile uses 3–511 strictly monotone angles within ±85° at least 0.001° apart. Use an even 32–2048 pixel width and height and even depth 2–512. The selected input and output each have a 512 MiB pixel limit. The profile uses aligned Y, linear backprojection, no cosine stretching, an unweighted branch, no CTF correction and the IMOD radial ramp at 0.35 cycles/pixel with Gaussian sigma 0.035. Effective cutoff reflects the native integer bin. Angular compensation uses the two nearest increments with relative weights 3 and 1. The native control, log, exact input, angles and perpendicular output remain available. The latter is stored as X, negative Z, Y. Flip the depth axis after permutation to get the published XYZ volume. Its first voxel center in Å is −(size − 1) × pitch / 2 on each axis. WedgeTomo checks a separate Fourier calculation at every voxel before publishing. Reject peak or RMS deviations above 0.001 or 0.0002 of peak density, respectively. See the [verification protocol](verification.md).

**Maps.** Volumes have mode 2, ispg 1, full XYZ grid, zero starts and no extended header. Set **origin_A** to the XYZ coordinates of the first voxel center matching the header. It defaults to zero. The declared decimal pitch is retained after checking each float32 cell length divided by its grid size within 1e−6 relative tolerance. Leave historical producer, algorithm and weighting unset unless known. For a standalone volume supply null **projections** and **parent_sha256** with an empty **included** list. A linked volume embeds a complete resampled source, its exact digest and matching included IDs, XY dimensions and sampling. Exported images are available in the job's outputs directory. The immutable project object and **job.wtmd** remain authoritative for transfer with the [metadata commands](metadata.md).

### Checking a transferred series

Each scientific job that carries a Stage 4 intake stores an ordered digest for each intake member in the effective setting **intake_series_sha256**. The digest covers the scientific record and each asset role, branch, content digest, kind and size. Paths and locator state can change when the receiving project imports a copy. A standalone reader verifies the record, acquisition permutation, selected identities and section order. The original operation also has to agree with its recorded pitch, intake profile and detector settings. These internal consistency checks do not authenticate an untrusted sender. Use a separately supplied file digest to identify the intended snapshot.

With a supplied asset root, import checks the preserved intake document against the canonical fields, including original transforms and assignments. It verifies available volume headers, section digests and EER histograms. The optional detector packages remain separate from the offline CPU environment. A missing file stays explicitly unresolved. Native execution requires all necessary assets and a fresh compatibility check.

For this explicit format, frame totals and preceding known exposure increments have a relative rounding allowance of 1e−6. All exclusions still contribute to prior dose. In TIFF strips, the first LZW end code must terminate the stream. Only zero padding is allowed, including one byte when the pinned encoder ends exactly on a byte boundary. Reconstruction checks the staged files against their declared controls before and after launch. It predicts **every voxel** from the projection ledger, including voxels near and outside the detector boundary. A signed-depth comparison uses a peak error of at most 0.001 and an RMS error of at most 0.0002 relative to the largest absolute output value. The earlier interior and seven-row checks keep their RMS limits. Insufficient signal blocks publication. This calculation uses row strips with a maximum 32 MiB accumulation array. Allow time for the CPU check as well as the native run, especially on large data. The check honours cancellation and the execution deadline.

For derived images, the standalone reader verifies the producing operation, resolved defaults, geometry, native controls and the connection between each result and its file in the output list. When the original output record is available, transfer also checks each ordered section against its saved digest. With a retained source stack and fitted mapping, transfer replays bilinear sampling for every aligned section. This check applies to collected results as well as individual jobs.

### Transfer of derived data

Transfer the original **record.json** with the data. Each new intake, image task and result set also binds the ordered members and execution record there. These checks cover reader versions, the per-frame event ledger, selection order, gain, binning and interpolation history. They remain valid after project relocation. A result set has its own record even when it gathers tasks with different inputs. Preserving only the snapshot still supports offline inspection. Presenting pixels with a missing producer record prevents adoption as verified scientific inputs.

When the original files are present, readback checks each integrated image against its exposure, each applied fixed fit against its source and each selected IMOD input against the corresponding aligned projection. The native perpendicular map stores X, reversed Z and Y. Every stored row must agree with the canonical XYZ volume after this permutation. Conditioning on the selected views preserves exclusions without changing the original exposure ledger. Use the expected snapshot checksum from the producing project. Internal consistency checks alone cannot authenticate a rewritten snapshot and a coordinated replacement of all evidence.

Each execution that includes intake data records the SHA-256 of its original **record.json** as **intake_record_sha256**. Transfer checks the producer operation and adapter version, then compares the record to the snapshot and supplied products. Intake records must agree on the reader builds, input checksums and ordered views. Task records require successful validation and input rechecks. Selection and result records must name the same ordered series, chosen revisions, reasons, missing series and previous version as the published job. An unknown adapter version cannot waive these checks. Development snapshots from before these bindings were introduced need to be regenerated from the original inputs before transfer.

The logical role **intake.json** remains fixed when files move. For detector inputs, transfer with original assets decodes each available movie again using the documented readers. Install the detector extra on the receiving system before adopting TIFF or EER pixels. A snapshot on its own remains inspectable without these packages. For integrated movies, the receiver checks the gain orientation and recomputes the image for each available source, including excluded views. For EER the receiver compares every frame count and every grouped histogram with the coded addresses. Counting events per group alone would miss a displaced event.

An exclusion task must name the same view IDs and reason in its request, execution and affected ledger rows. Earlier exclusions persist. The receiver recomputes coordinate and rigid export tables from the portable physical transforms. For a derived volume it compares the native log with the actual image headers, pitched dimensions, data mode, projection angles, filter and completion count. IMOD prints the angles sorted in increasing order. The control file and corresponding input sections retain the selected source order. With the selected stack and native map present, the receiver repeats the signed, full-volume backprojection check before accepting the result. It verifies extrema, resampling count, sample count and reported errors on individual jobs. Allow the same time for this validation during transfer as during the original reconstruction.
