# R5 · PyTom Match Pick for WedgeTomo

**Supported route.** Match prepared float32 MRCs on one RTX 2080 with an explicit C1 list and tilt metadata. Reload the original job for extraction. Preserve the raw rows and convert them for the target reader. Three synthetic centers and all three rotations survived the GPU search, a cropped search, both extraction formats and both native reader checks. The same-shape wrong map failed a provenance check. The two PyTom STAR files each need target-specific metadata for this route.

**Limits.** One synthetic right-handed grid, identical reference and tomogram polarity, no upstream resampling, no reconstruction, no inference about real-data accuracy. The full-range control retains a radial cutoff and soft boundary. Treat the tilt experiments as checks of software behavior. Confirm the reconstruction's frame, contrast and prior corrections separately. The reader tests stop before scheduling Warp work or extracting RELION particles. No WedgeTomo code changed.

**Review.** Independent **PASS** on attempt 2 of 2 for A–G and all six implementation actions, 2026-12-16 UTC. Storage also passed. The [independent review](#independent-review) reproduced every result on the same RTX 2080. The strict replay exited 1 because the host driver changed from 610.74 to 610.88. The original environment record is unchanged.

## Reproduce and locate the evidence

Run from the project root on this machine. The argument must be a nonexistent directory. A replay builds the two readers in temporary storage, generates inputs and truth before launching the installed CLIs, retains local maps and logs, then compares compact outputs with the pinned record and checks this document. Allow space for the build. Use a different output directory for each invocation.

```bash
export BIN="$PWD/.r5-env/bin"
"$BIN/python" -B fixtures/pytom_r5/replay.py /tmp/pytom-r5-new
```

The working directory for all recorded PyTom calls is the new directory, denoted by `$RUN`. The ledger `fixture/evidence/commands.sh` records exact argument order and STAR renames. Use the replay entry point to supply directories, derived files and the expected failure. `fixture/evidence/observed.json` contains per-run jobs, map digests, statistics, peaks, controls, native outputs and process status. `fixture/evidence/truth.json` contains the independent predictions and input hashes. The compact record replaces absolute working and executable directory prefixes and drops STAR timestamp comments. Full local logs use the case names. The sole entry point is `fixture/replay.py`. Helpers are `fixture/generate.py`, `fixture/interchange.py` and `fixture/ledger.py`. Here fixture means `fixtures/pytom_r5`.

**Pins.** The Linux environments checked had no installed PyTom CLI. I created the project-local Python 3.12.9 venv and installed the 0.14.1 wheel. Every installed PyTom Python module matches the clean checkout byte for byte. `fixture/evidence/environment.json` gives the versions, paths, registrations, module digests, GPU UUID and build tools. Device 0 is an NVIDIA GeForce RTX 2080, driver 610.74, CUDA driver API 13030 and CuPy runtime 12090. CuPy 14.0.1 comes from cupy-cuda12x. The upstream distribution declares the literal package cupy so pip check reports it missing. The binary wheel supplies that import and ran the kernels. For a fresh venv install the recorded packages together using pip install --no-deps with the packages array as individual arguments. Do not install a second CuPy provider. The exact evidence comparison targets this machine.

References give inclusive lines and an anchor on the first line. P is the package under `external_source/pytom-match-pick/src/pytom_tm`, T its repository root, V the installed voltools 0.6.0 package. R and W refer to the fetched reader pins. Replay checks clean revisions, anchors, cited fixture paths, command lines, quantitative tables and the compact record.

| Key | Revision | Source |
| --- | --- | --- |
| P, T | a0b1e4b8ff199c47c88d1c23dafd25f8da30b74f | local tag 0.14.1 |
| R | e7823d2650c1ee752f819f27ab173c1839a05b47 | 3dem/relion in `.r5-readers/relion/src/jaz` |
| W | 6e93cafb8051cf98bd163838e0e5a488bf274224 | Warp reader source in `.r5-readers/warp` from github.com/warpem/warp |

The RELION build uses the Warp conda environment's g++ 9.5.0 and headers. The Warp build uses the local `.r5-dotnet` SDK 10.0.405 and a temporary archive of the pinned projects with NuGet dependencies. The installed WarpTools dev37 executable was not used. See `fixture/build-reader.sh`, `fixture/reader.cpp`, `fixture/build-warp.sh`, `fixture/warp.csproj` and `fixture/Program.cs`.

## A · Execution and job lifetime

**Observed.** The baseline used the following calls, with pre-existing empty base and generated i directories under the run directory. Each extraction writes the same file. Archive it immediately.

```bash
$BIN/pytom_match_template.py --tomogram i/box.mrc --template i/probe.mrc --mask i/mask.mrc --destination base --angular-search i/angles.txt --gpu-ids 0 --rng-seed 517 --log debug --tilt-angles -90 90
$BIN/pytom_extract_candidates.py --job-file base/box_job.json --particle-diameter 50 --number-of-particles 10 --cut-off 0.9
mv base/box_particles.star baseraw.star
$BIN/pytom_extract_candidates.py --job-file base/box_job.json --particle-diameter 50 --number-of-particles 10 --cut-off 0.9 --relion5-compat
mv base/box_particles.star baser5.star
```

**Trace.** Registered match_template parses input, creates TiltSeriesMetaData and TMJob, passes default splits (1,1,1) and GPU list [0] through run_job_parallel to start_job in-process. TemplateMatchingGPU selects the device, allocates CuPy arrays and GPU textures, correlates, then copies results to host. The device probe executed a CuPy reduction. Each valid match printed `Progress job_0 on device 0:` and completed its angle loop. Device identity and argv live in the sidecar. No GPU selection or split recipe is recoverable from the main JSON alone.

`T/pyproject.toml:50-51@pytom_match_template.py` · `P/entry_points.py:623-1196@match_template` · `P/parallel.py:67-109@split_job_efficiently` · `P/parallel.py:111-145@run_job_parallel` · `P/tmjob.py:975-1132@start_job` · `P/matching.py:119-207@TemplateMatchingGPU`

**Supply.** The tomogram stem sets the output prefix. Read standard MAPC/MAPR/MAPS 1/2/3 on disk as [z,y,x], transpose to logical [x,y,z]. Our origin and starts are zero. Require consistent isotropic positive spacing on all three MRCs, finite data, a smaller cubic template, same-shaped nonempty mask and nonzero masked variance. PyTom checks each header for anisotropy and template/mask shape, compares tomogram and template spacing to three decimals, and can warn then override spacing. WedgeTomo should reject conflicts, including the mask, and handle noncanonical axes or origins before submission. The omitted spacing and explicit 2.5 Å produced identical maps. Search bounds are zero-based half-open, within the original dimensions.

**Retrieve.** Match writes box_scores.mrc, box_angles.mrc, then box_job.json. Debug also writes template_psf.mrc and template_convolved.mrc. The latter two are diagnostics. The JSON stores absolute Path fields for input MRCs and output directory, search intervals, original dimensions, voxel size, version, metadata and parameters. It retains the custom angle argument as the relative string i/angles.txt. Reload constructs a new TMJob, reads headers, checks the list and restores counts and statistics. Extraction re-reads the list and maps from the stored locations. Preserve cwd or supply absolute paths from the start. Moving only the JSON can silently point back to an older directory. The particle diameter is null for this explicit list. Pass it at extraction along with count, cutoff policy, mask override and dialect.

`P/io.py:313-355@read_mrc_meta_data` · `P/io.py:357-396@write_mrc` · `P/io.py:398-416@read_mrc` · `P/tmjob.py:272-568@__init__` · `P/tmjob.py:621-662@write_to_json` · `P/tmjob.py:30-117@load_json_to_tmjob` · `P/entry_points.py:454-621@extract_candidates`

## B · Independent geometry and search

**Prediction.** Use right-handed XYZ column vectors with voxel center p at 2.5p Å. The grid is 96×80×72. The 25³ reference has pivot (12,12,12), five unequal Gaussian lobes with noncoplanar centers and a binary sphere of radius 10. Sample each rotated density directly at integer offsets u by evaluating the analytic function at Rᵀu. Seed 517 gives background noise of standard deviation 0.008. The independent generator uses elementary sine and cosine matrices, no upstream resampling or Euler converter. It saves matrices, oriented landmarks, coordinates and expected IDs before any match.

**Index rule.** Use the exact unsorted `fixture/evidence/angles.txt` with three space-separated numbers per line, one literal space between tokens, radians, no header. Constrain a,c to [0,2π), b to [0,π]. For a row (a,b,c), the observed active template-to-volume matrix is

```text
R = Z(c) X(b) Z(a)
u_world = R u_template
R_inverse = Z(-a) X(-b) Z(-c)
```

The voltools rzxz pullback negates the angles and uses the inverse matrix to sample the source. Rotation centers default to (shape−1)/2. Keep the odd cube to align with the matcher's integer padding center. The list is sorted numerically by tuple for this version, then filtered on **a < 2π/n**. Angles are neither wrapped nor deduplicated by that test. In Cn, R and R Z(2πk/n) are equivalent around template Z. Compare by minimizing acos(clamp((trace(RᵀS Z(2πk/n))−1)/2)) over k. In the derived C2 search the first-angle test retained six of eight entries, including (1.5,0.74,4.1), and discarded (0.47+π,1.09,2.22). All six IDs occurred. The discarded partner equals R Z(π), and left multiplication fails. This tests the reduced search on the same asymmetric fixture. Only use Cn on a reference with that actual symmetry. The get_angle_list docstring's Z2 language is misleading.

For numeric search, input is degrees. Choose the first HEALPix nside with pixel count ≥4π/δ² for δ in radians. Use pixel azimuth and polar angle for a,b and ceil(360/δ_deg) uniform endpoint-excluded c values. Without explicit search the CLI requires diameter D and uses a radian increment max(2h,low-pass resolution)/D converted to degrees. Preserve realized tuples and version for decoding.

`P/angles.py:12-68@angle_to_angle_list` · `P/angles.py:70-101@load_angle_list` · `P/angles.py:103-158@get_angle_list` · `V/volume.py:103-124@transform` · `V/utils/matrices.py:30-91@rotation_matrix`

**Preparation.** Prepared MRCs bypass template creation. Match reads as supplied, optionally mirrors template and mask along X and optionally negates only the template. Both are off. Use a common polarity and physical sampling. Center the intended rotation pivot yourself. Mask remains fixed by default. A nonspherical mask requires --non-spherical-mask, which rotates the mask each time and recomputes local deviations using the initial mask sum. Filter the padded full tomogram before cropping. Rotate the template by filtered B-spline interpolation, apply the combined Fourier filter on its own grid, then normalize and mask. The filter product on each operand includes optional Gaussian bandpass, optional whitening, then wedge. Whitening, random-phase correction and half precision are off. Low and high cutoffs are Å resolutions, Gaussian half-amplitude at 1/resolution, high-pass is the complement, and low-pass resolution must be numerically smaller if both are set. The 10 Å test halves both operands at the tested frequency. Do not apply the same attenuation again upstream.

`P/tmjob.py:664-697@_generate_filters` · `P/tmjob.py:699-719@_filter_full_tomogram` · `P/weights.py:150-179@create_gaussian_low_pass` · `P/weights.py:212-261@create_gaussian_band_pass` · `P/matching.py:14-92@TemplateMatchingPlan` · `P/matching.py:210-351@run` · `P/matching.py:357-388@correlate`

## C · Decode and validate the maps

**Source.** Both maps are float32 mode 2 on the logical search shape. For each location, take the greatest masked local normalized cross-correlation over rotations. For weights m and W = sum m, subtract each masked mean and divide the weighted sum of centered products by W times the two population standard deviations. The GPU computes local moments by FFT, replacing local variance ≤1e−18 by 1 before taking its square root. The strict improvement kernel keeps the earlier ID on ties. Scores and angles start at −∞. A final flip and roll reconcile conjugation and padding. Use the written grid directly. Angle voxels are **zero-based integer IDs stored as floats**. Zero is valid. Reject nonfinite, fractional, negative or out-of-list IDs and lists beyond float32 consecutive-integer capacity. Keep the exact sorted, reduced list with both maps.

The output represents the whole search window. FFT edges can sample wraparound or padding. Require complete support for accepted centers. For this cube require at least 12 voxels to each window edge in addition to extraction's own check. For crop [4,94) × [5,77) × [3,67) the maps have shape 90×72×64. Add (4,5,3) to a map index exactly once.

**Observed.** Independent maxima using a ±12-voxel exclusion box, then extraction in descending order, matched truth one-to-one. All center errors were zero and each winning matrix was the predicted one.

| XYZ | Sorted ID | LCC | Crop index | Crop LCC |
| --- | --- | --- | --- | --- |
| [41, 57, 36] | 5 | 0.98986447 | [37, 52, 33] | 0.98986435 |
| [21, 27, 24] | 0 | 0.98974955 | [17, 22, 21] | 0.98974943 |
| [69, 23, 44] | 2 | 0.98833883 | [65, 18, 41] | 0.98833871 |

Unfiltered spatial Pearson correlations under the binary mask were 0.994977 at identity, 0.201082 with the identity template at the second pose and 0.013717 at the background control. The GPU maximum over orientations at that background voxel was 0.026260. For the second pose the inverse, reversed outer angles, negated angles, Y middle axis and next index miss by 44.15°, 93.79°, 104.82°, 86.02°, 149.52°, respectively.

**Acceptance bounds.** A 0.49-voxel Euclidean bound distinguishes adjacent grid points. The included poses are exact samples so require the exact predicted index and less than 0.001° matrix error, allowing six-decimal output and single-precision trigonometry. Require 0.0001 Å for centers and transformed landmarks, 10⁻⁶ for printed scores and 2×10⁻⁵ for repeat-map differences with unchanged IDs. For this weak-noise fixture only, require peak >0.93, background and wrong-pose controls <0.5 and unfiltered identity within 0.035 of the filtered score to allow noise and the residual wedge. These are fixture gates. The pinned replay additionally checks exact content hashes.

`P/correlation.py:69-101@normalise` · `P/matching.py:391-427@std_under_mask_convolution` · `P/matching.py:430-436@Update scores` · `P/tmjob.py:1083-1132@angle_ids`

## D · Acquisition and filter ledger

**Supply.** For an already aligned tilt axis along Y with zero leveling, provide either two angular bounds in degrees or an ordered .tlt/.rawtlt file. PyTom requires tilt input on this route. Without per-tilt weighting, use the extrema. Full ±90° serves as the closest CLI control to unweighted matching. At normalized radius >1 both wedges zero frequencies. At kx=0 the full-range binary boundary can still transmit half amplitude. The negative and positive X sides matter. In the reduced Fourier grid kz≥0, with x proportional to signed FFT index kx, a sampled tilt plane satisfies z = x tan(α) in normalized coordinates. For the cube, (−4,0,4) and (4,0,4) probe −45° and +45°. Both passed at full range. Only the former passed for [−60°,30°]. The axial (0,0,4) weight fell from 0.5 to 0. Use reconstruction-specific signs and test this direction convention before importing a different frame.

The derived inputs are `fixture/evidence/views.tlt`, `fixture/evidence/dose.txt` and `fixture/evidence/focus.txt`. The original view index is tilt-sorted, not acquisition order. Remove the interior view from every list together. Carry the cumulative incident exposure including prior irradiation. No dose re-summing or sorting by dose. The code accepts supplied cumulative values directly and cannot establish whether a producer used start, midpoint or end of exposure. Here values denote dose through the view.

| View | Tilt ° | Dose e⁻/Å² | Focus µm | Retained slot | cos tilt | Dose factor at 0.1 Å⁻¹ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | -60 | 12 | 1.1 | 0 | 0.500000 | 0.886920 |
| 1 | -30 | 6 | 1.3 | 1 | 0.866025 | 0.941765 |
| 2 | -15 | 4 | 1.6 | removed | — | — |
| 3 | 0 | 2 | 1.9 | 2 | 1.000000 | 0.980199 |
| 4 | 30 | 9 | 2.2 | 3 | 0.866025 | 0.913931 |

**Branches.** limited uses the file alone. fan adds --per-tilt-weighting, dose adds only --dose-accumulation to fan, ctf adds only the microscope/defocus bundle to fan and flip changes ctf to --tomogram-ctf-model phase-flip. See the ledger for exact flags. Use unique, ordered angles with meaningful adjacent spacing. The template fan uses a ramp for overlap based on minimum adjacent angular separation, cos(α), optional per-view CTF and exp(−Dq²) at q in Å⁻¹. Plane interpolation can yield signed residuals. The tomogram always gets the binary branch. That branch ignores dose and, **when CTF data exist, multiplies by the CTF of slot floor(n/2)**, here slot 2. Without the fan this also applies to the template. Thus the observed behavior includes a second CTF application to the volume even though the option describes template preparation. Preserve the reconstruction's correction history and model choice.

Require one focus value or one per retained tilt, one dose per retained tilt, and the full CTF bundle. The CLI converts 300 kV to 300000 eV electron energy, 2.7 mm Cs to 0.0027 m and positive defocus µm to m. Amplitude contrast is a fraction (0.07), phase shift degrees (0). Gradient handedness 0 disables patch corrections. Do not pass CTF flags for an already CTF-modulated template. Use an unmodulated reference, omit the model flag for uncorrected reconstruction and choose phase-flip only for matching phase-flipped data. Omit focus and its companions when not modeling CTF. No compensation for other prior filters is established. Exclude automatic RELION/Warp metadata branches here because they override manual options. Do not mix the two tilt input switches. A single pair of bounds cannot represent a full view ledger.

**Independent samples.** At (6,0,0) of the 25³ template, q = (6/12)/(2h) = 0.1 Å⁻¹ in the program's grid. For the tomogram sample use (24,0,0). For the central plane, ramp and cosine are one. At positive defocus predict sin[π(λΔf q² − Cs λ³ q⁴/2) + asin(0.07)] using λ = 0.0196875 Å and lengths in Å. Phase flipping takes absolute value on each plane before interpolation. The last two columns sample (−4,0,7) and (7,0,4) near −60° and +30°. With q² = 65/3600, expected fan weights are 0.5 and 0.866025 before dose. Check within 0.01 off-axis and 0.005 on-axis for plane interpolation. Template values come from the GPU run's debug filter. Tomogram values are Fourier ratios from reloading the actual jobs and filtering the input again, checked within 0.00002.

| Run | Plane prediction | Template | Tomogram | Template −60° | Template +30° |
| --- | --- | --- | --- | --- | --- |
| base | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| low | 0.500000 | 0.500000 | 0.500000 | 0.286071 | 0.286071 |
| limited | 1.000000 | 1.000000 | 1.000000 | 0.473905 | 0.526095 |
| fan | 1.000000 | 0.999720 | 1.000000 | 0.499360 | 0.863635 |
| dose | 0.980199 | 0.979927 | 1.000000 | 0.402182 | 0.734121 |
| ctf | -0.701255 | -0.701535 | -0.701260 | -0.225765 | -0.719326 |
| flip | 0.701255 | 0.700986 | 0.701260 | 0.250099 | 0.744911 |

**Map effects.** Each comparison uses the entire equal-shaped grid. Changed IDs count voxel differences. The c2 row tests list reduction, without imposing a symmetry on truth. The weighted runs use the original synthetic tomogram, so a score change does not establish correct physical signs.

| Run | Compare with | Max LCC | Max absolute ΔLCC | Changed IDs |
| --- | --- | --- | --- | --- |
| repeat | base | 0.9898645 | 0.0000000 | 0 |
| explicit | base | 0.9898645 | 0.0000000 | 0 |
| low | base | 0.9911698 | 0.1740261 | 137672 |
| c2 | base | 0.9898645 | 0.6493993 | 171485 |
| limited | base | 0.9946408 | 0.4269288 | 316167 |
| fan | limited | 0.8922962 | 0.1875430 | 177090 |
| dose | fan | 0.8921947 | 0.0068060 | 8105 |
| ctf | fan | 0.6601601 | 0.3525256 | 374118 |
| flip | ctf | 0.8664700 | 0.3003026 | 335533 |
| recovery | base | 0.9898645 | 0.0000000 | 0 |

`P/io.py:143-178@ParseTiltAngles` · `P/entry_points.py:1023-1130@parse_args` · `P/dataclass.py:83-110@__post_init__` · `P/weights.py:263-358@create_wedge` · `P/weights.py:361-443@_create_binary_wedge` · `P/weights.py:446-599@_create_tilt_weighted_wedge` · `P/weights.py:602-657@create_ctf`

## E · Extraction and candidate ledger

**Trace.** Use raw LCC, not a z-score, for --cut-off. The default threshold is σ√2 erfc⁻¹(2F/N), with F the expected false positives, N the searched voxels times rotations and σ the square root of the average squared per-rotation correlations in the ROI. It is not the deviation of the maxima map. A negative explicit cutoff is clamped to zero. Disable top-hat for this contract. The CLI may use a job mask, an extraction override, or ignore both. Supply a finite full-tomogram binary mask, sliced to the ROI, and keep only positive voxels.

Baseline N = 4423680, σ = 0.028968241. With one expected false positive, the predicted cutoff was 0.146162013. The three-row automatic run wrote 0.146162.

**Suppression.** Radius r = floor(diameter/(2h)) = 10. Reject r < 1. Zero the first and last r slices per axis. Repeatedly take nanargmax in logical array order, stop at score ≤ cutoff or the count limit, then suppress a neighborhood. The call passes r as the third positional argument of spherical_mask. That parameter is smoothing. With σ = r and default cutoff, even the cube corners have nonzero mask weight, so the equality-to-zero test deletes the **entire inclusive cube** around a winner. A Euclidean minimum-distance postfilter can remove extra picks but cannot recover already suppressed ones. If exact radial selection matters, select from the preserved maps separately.

**Derived test.** A disposable copy retains the job settings and orientation grid and replaces scores with these values on zero background. Only (60,60,40) is masked out. The cutoff is 0.5. A separate call at cutoff 1 on base gave exit 0 and a complete labeled particles loop with zero rows.

| XYZ | LCC | Prediction | Selected at cap 10 | At cap 2 |
| --- | --- | --- | --- | --- |
| [9, 30, 30] | 0.999 | border | no | no |
| [60, 60, 40] | 0.995 | mask | no | no |
| [25, 25, 25] | 0.99 | keep | yes | yes |
| [31, 25, 25] | 0.98 | near | no | no |
| [35, 35, 35] | 0.97 | corner | no | no |
| [36, 25, 25] | 0.96 | keep | yes | yes |
| [65, 32, 22] | 0.95 | keep | yes | no |
| [75, 55, 30] | 0.5 | equal | no | no |

The coordinate and score checks use `fixture/evidence/select.star`, `fixture/evidence/cap.star`, `fixture/evidence/auto.star` and `fixture/evidence/empty.star`. WedgeTomo must check full box support, any stricter physical separation, and target-specific exclusions before export. Enforce such restrictions before truncation when counts matter.

`P/extract.py:165-392@extract_particles` · `P/mask.py:5-36@spherical_mask` · `P/mask.py:39-106@ellipsoidal_mask`

## F · Convert once at the reader boundary

**Supported frames.** Assume identical right-handed axes, no reflection, zero array starts, registered origins and unbinned dimensions U = 2 × (96,80,72). Unbinned pixel s = 1.25 Å, binning b = 2 and h = bs = 2.5 Å. These are explicit test metadata. Never infer unbinned geometry solely from a binned MRC. Require a known registration or reject the conversion. Index i is local to the score map, o is the search origin. The zero-based center is p = i+o, world position x = hp, and unbinned index u = bp. Extraction already adds o. Inverse i = x/h−o. No extra half-voxel or one-based offset.

**Angles.** The STAR triplet (Rot,Tilt,Psi) in degrees encodes a passive matrix Q = Z(Rot)Y(Tilt)Z(Psi), using degree arguments here. PyTom obtains Q by decomposing Z(−a)X(−b_angle)Z(−c) as intrinsic ZYZ, where b_angle is the middle search angle. Both target matrix routines give Qᵀ, the active R mapping template landmarks into the tomogram. For a nonsingular pose one forward choice is (90°−a_deg,b_angle_deg,−90°−c_deg), wrapping outer angles. Inverse a = 90°−Rot, b_angle = Tilt, c = −90°−Psi, with outer angles reduced modulo 360° and all converted to radians. At singularities compare matrices, since individual angles are arbitrary. Apply Rᵀ to invert a world landmark after subtracting x. No Euler reordering, additional transpose or sign change on the exported triplet.

**Raw PyTom.** Both variants use data_particles with one loop. Ordinary columns in order are rlnCoordinateX/Y/Z (pixels), rlnAngleRot/Tilt/Psi, rlnLCCmax, rlnCutOff, rlnSearchStd, rlnDetectorPixelSize and rlnMicrographName. Each slash denotes separate columns with the shared prefix. With --relion5-compat the first triplet becomes rlnCenteredCoordinateX/Y/ZAngst and the final pair becomes rlnTomoTiltSeriesPixelSize and rlnTomoName. Manual metadata uses h(p−shape/2) and writes h in the row. With RelionTiltSeriesMetaData a separate branch uses (p b−(shape b/2−1))s. That branch would add one unbinned pixel relative to the pinned reader's center under these assumptions. Exclude it here. The compatibility name can lose a rec_ prefix. Warp-specific metadata can rewrite an Apx suffix. Resolve identity from the project manifest.

**RELION.** Use the pinned ParticleSet reader with data_optics followed by data_particles. Supply one optics row with rlnOpticsGroup 1, rlnOpticsGroupName g1, rlnTomoTiltSeriesPixelSize 1.25, rlnVoltage 300, rlnSphericalAberration 2.7 and rlnAmplitudeContrast 0.07. Supply matching group 1, exact rlnTomoName box, unique rlnTomoParticleName box/k, centered Å coordinates and standard angle columns. No separate subtomogram orientation or motion. Without optics the reader needs a corresponding TomogramSet to synthesize it. A pixel column in particles alone is insufficient for this standalone read. The general block is omitted, defaulting stack2D to false. Names here are identifiers, not paths. Keep the STAR file path separate.

For optional origin vector d in rlnOriginX/Y/ZAngst, write C = (u−U/2)s + d. Read u = U/2 + (C−d)/s with origin application enabled. ParticleSet uses A_sub d when shifts apply and A_sub A_particle for orientation. Our A_sub is identity. Group lookup subtracts one, position lookup adds no one. Use d = 0 by default. Replace the row pixel metadata with the real optics scale. Reject mixed coordinate dialects, missing groups, partial Euler sets and unmodeled subtomogram transforms.

**Warp.** Use ts_export_particles single --input_star with --coords_angpix 2.5 and no normalized coordinates. Write one data_particles loop with rlnMicrographName equal to the exact tiltSeries.Name including extension (box.tomostar), rlnCoordinateX/Y/Z and all three angle fields. Grouping uses the literal name. A stem or directory path can miss the lookup. The reader prefers rlnMicrographName over rlnTomoName and returns zero angles if any Euler column is absent. It requires the ordinary coordinate columns. Exclude multitable joins and centered-only input on this route.

Write W = p + d/h for Å shifts with rlnImagePixelSize = h. Read x = (W−d/h)h. With no shifts omit both the shift and pixel columns, using the explicit CLI scale. Pixel shifts take precedence over Å shifts and are subtracted directly. Å shifts require rlnPixelSize or rlnImagePixelSize. rlnDetectorPixelSize does not satisfy that branch. Reject ambiguous units. GetEulerAngles returns degrees unchanged. The native probe calls the actual parser, validator, coordinate and angle methods and then applies the explicit scale and Warp's Matrix3.Euler in radians. Name grouping and CLI scale assignment were checked in source. No .tomostar file or downstream export was required.

**Worked generic row.** Map index (65,18,41) plus (4,5,3) gives (69,23,44). Sorted ID 2 gives (0.47,1.09,2.22) rad. The world center is (172.5,57.5,110) Å and RELION returns (138,46,88) unbinned pixels. Below are the ordinary PyTom, compatible PyTom, adapted RELION and adapted Warp rows in order. The adapted RELION order is name, particle name, group, C, angles. Warp uses file name, W, angles.

```text
69	23	44	63.070984	62.452400	142.803369	0.988339	0.900000	0.030913	2.500000	box
52.500000	-42.500000	20.000000	63.070984	62.452400	142.803369	0.988339	0.900000	0.030913	2.500000	box
box box/3 1 52.5 -42.5 20.0 63.070984 62.4524 142.803369
box.tomostar 69.0 23.0 44.0 63.070984 62.4524 142.803369
```

The first lobe at offset [12.5, 2.5, -5.0] Å lands at [160.009031, 60.589444, 114.683059] Å. Repeating with d = (2.5,−5,1.25) Å gives C = (55,−47.5,21.25) and W = (70,21,44.5). Both readers returned the same original centers and poses. The independent loop parser checks columns and calculates positions and matrices separately. Native outputs are checked against every truth landmark. For angle distance on float matrices replay first checks singular values within 10⁻⁶ of one and projects to the closest rotation. The native C++ probe supplies U/2 explicitly. The tomogram reader source establishes that center. Neither probe tests reconstruction registration.

See `fixture/evidence/cropraw.star`, `fixture/evidence/cropr5.star`, `fixture/evidence/relion.star`, `fixture/evidence/warp.star`, `fixture/evidence/relion-shift.star` and `fixture/evidence/warp-shift.star`. Preserve original scores and map indices in a separate row crosswalk keyed by run and particle ID. The fixture uses one-based descending rank k to associate box/k with the kth cropped peak. This is independent of the zero-based map ID.

`P/extract.py:333-435@remove relion5` · `P/angles.py:160-191@convert_euler`

`R/tomography/particle_set.cpp:22-178@ParticleSet::read` · `R/tomography/particle_set.cpp:355-379@ParticleSet::getPosition` · `R/tomography/particle_set.cpp:381-426@ParticleSet::getSubtomogramMatrix` · `R/tomography/particle_set.cpp:562-580@ParticleSet::getParticleOffset` · `R/tomography/particle_set.cpp:589-619@ParticleSet::getParticleCoordDecenteredPixel` · `R/tomography/particle_set.cpp:633-665@ParticleSet::getOpticsGroup` · `R/tomography/tomogram_set.cpp:153-313@TomogramSet::loadTomogram` · `R/math/Euler_angles_relion.h:38-49@Euler::anglesToMatrix3`

`W/WarpTools/Commands/Tiltseries/ExportParticlesTiltseries.cs:20-58@ts_export_particles` · `W/WarpTools/Commands/Tiltseries/ExportParticlesTiltseries.cs:111-318@ExportParticlesTiltseries` · `W/WarpTools/Commands/Tiltseries/ExportParticlesTiltseries.cs:431-447@ParseRelionParticleStar` · `W/WarpTools/Commands/Tiltseries/ExportParticlesTiltseries.cs:530-706@ValidateInputStar` · `W/WarpLib/Movie/Movie.cs:47-47@Name` · `W/WarpLib/Tools/Matrix3.cs:231-264@Euler`

## G · Completion and recovery

**Observed.** Omitting tilt angles in invalid exited 1 with “A minimal run requires tilt angles.” The destination stayed empty. The recovered run used a new directory, restored the bounds and exited 0 with both maps identical to base and both STAR variants reproduced. In stale, a disposable copy of the base job and angle file was paired with the low-pass score map. It passed dimensional, finite and index checks. The fixture validator rejected the score digest before extraction. This rejection belongs to the integration checks. PyTom JSON contains no such binding.

**WedgeTomo policy.**

1. Preflight readable headers, axes, units, geometry, polarity, nonconstant masked density, adequate margins, valid sorted search, aligned metadata counts, GPU health and a new writable destination. Record a unique run ID, cwd, command, versions and hashes of all inputs. Save the actual effective angle tuples.
2. Require exit 0 and completed device loop, then independently open both expected maps and the final job. Reject missing or partial results, wrong prefix or resolved paths, wrong shape or scale, invalid IDs, nonfinite scores or statistics, nonpositive σ and inconsistent search counts. Preserve logs outside the destination. Compute trusted digests at production time. The replay uses SHA-256 over contiguous logical XYZ float32 bytes with headers checked separately. Bind both digests to the job, inputs, device, version and list. Recheck before reuse.
3. Require a new STAR after every successful extraction. Verify schema even for zero rows, cutoff, order, uniqueness, count, border, allowed mask, suppression, score and orientation against source voxels. Reconcile both adapters against physical pose and identifiers. Distinguish valid empty selection from unreadable, missing, stale or failed output. Do not feed empty loops to a reader that expects particles.
4. Invalidate matching on source, geometry, search, mask, preprocessing, executable or acquisition changes. Extraction-only changes can reuse a verified map pair. Regenerate interchange when target geometry, scale, optics, identity or reader changes. Quarantine failures and replay in a fresh directory. Publish the bundle only after validation.

## Independent review

**Attempt 1.** The original mechanical replay passed on driver 610.74. The independent review was interrupted before a verdict. It counts as the first submission.

**Attempt 2 · PASS · 2026-12-16 06:16 UTC.** A fresh verifier (`verify_r5_2`) reviewed the complete submission with report SHA-256 `120ab9a539637f33ce66f319e019121ab63e0a37284d4e53f5f9e52083cde576` before insertion of this verdict. Acceptance covers the synthetic integration route through the first reader in each of RELION and Warp within the limits above.

**Replay and environment.** Both readers built and all 23 CLI cases ran, including the expected invalid-input failure. The digests of all 12 map pairs matched. Of 22 compact files, 21 matched byte for byte, including all 14 STAR files, the command ledger and observed results. Only two digits changed in the driver version in `fixture/evidence/environment.json`. A host query confirmed 610.88 on the same GPU UUID and PCI address with the same CUDA API and runtime. The byte comparison in `fixture/replay.py` at line 332 correctly stopped with exit 1. Driver 610.74 was unavailable for the independent run. The verifier accepted the reproduced results with this difference recorded and ran the remaining unmodified document check separately on the fresh output. All nine generated sections and 55 source references passed. The verifier also checked 27 fixture paths, 17 installed modules and three clean source revisions.

**Storage · PASS.** The verifier extracted `checkpoints/pytom_r5_2026-12-16.zip` (SHA-256 `825a99a8f14e156914fd6f1ada049d067e84b12d5d638c631007f4ff80413f35`). All 35 entries had safe paths and valid checksums. The 33 original files matched both the manifest and the submitted workspace. The other entries were the manifest and checkpoint note.

The separate archive `checkpoints/pytom_r5_reviewed_2026-12-16.zip` preserves this verdict and both evidence sets. Compare `fixtures/pytom_r5/evidence` with `review/compact` inside that archive to see the driver difference.

| Milestone | Verdict | Independent evidence |
| --- | --- | --- |
| A · Execution | PASS | All 12 successful GPU loops ran on device 0. Explicit and omitted spacing gave identical maps. Job settings, paths and reload behavior agreed with source. |
| B · Search | PASS | The independent density calculation matched the input within 2.98 × 10⁻⁸. C2 retained six IDs. Applying symmetry on the opposite side missed by 124.905°. The 10 Å filter sample gave half amplitude. |
| C · Maps | PASS | Independent MRC parsing found exactly three voxels above 0.93 in both full and cropped maps. All three centers and IDs 0, 2 and 5 matched. The spatial correlations were 0.994977, 0.201082 and 0.013717. Repeat maps were identical. |
| D · Weighting | PASS | The asymmetric wedge passed −45° and excluded +45°. The inferred doses were 11.9865, 1.9997 and 8.9987 for expected values 12, 2 and 9. The predicted CTF was −0.70125995 and the measured value was −0.70126027. |
| E · Selection | PASS | Independent ranking reproduced all ten extraction outputs, including suppression, cap, mask, border, equality rejection and the valid empty loop. The predicted automatic cutoff was 0.14616201284. |
| F · Interchange | PASS | Both readers recovered all centers exactly. Maximum landmark errors including shifts were 1.43 × 10⁻⁷ Å for RELION and 1.84 × 10⁻⁶ Å for Warp. The inverse pose missed the generic landmark by 10.26 Å. |
| G · Recovery | PASS | Invalid input exited 1 with an empty destination. The stale score map failed its digest check. A fresh recovery reproduced both map digests and both normalized STAR variants. |

## Implementation actions

| Action | WedgeTomo decision | Review |
| --- | --- | --- |
| execute | Launch the pinned match and extract CLIs in a fresh run with explicit GPU and stable cwd. | PASS |
| supply | Stage registered MRCs, exact angular tuples and one consistent acquisition ledger. | PASS |
| convert | Restore the crop once, preserve the active pose, build optics or map the exact Warp name and scale. | PASS |
| retrieve | Load the job and both maps, then archive each STAR before the next extraction. | PASS |
| validate | Verify provenance, support, indices, selection and native physical interpretation before publishing. | PASS |
| preserve | Store input and output digests, geometry, argv, versions, logs and particle crosswalk with the run. | PASS |
