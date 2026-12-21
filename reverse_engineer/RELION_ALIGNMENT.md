# R1 · RELION tilt-series alignment

**Status** — **PASS** on formal attempt 3 at 2026-12-14 23:32:25 UTC. The user's instruction to begin the plan authorized R1. Started 2026-12-14 22:56:42 UTC. Hard stop 2026-12-15 01:56:42 UTC, including the interruption and all reviews. Fresh independent verifier sessions are available for up to three formal attempts.

**Scope** — `external_source/relion` at `e7823d2650c1ee752f819f27ab173c1839a05b47`, clean at entry. From the registered Python command through the first consumer of its STAR geometry. External dependencies stop at their Python interfaces. No native alignment program was executed. Results below distinguish source interpretation, synthetic observations and recommended WedgeTomo checks.

**Integration decision** — Use the batch command in a new directory, even for one series. Compare the actual output series and tilt identities to the requested set before accepting it. Three hazards drive this choice.

- A unique `--tomogram-name` fails model validation in both tested environments.
- A caught backend error can leave a success marker with missing results or a reference to stale data.
- A complete set of old projection rows overrides the five newly written alignment columns in the first geometry reader.

[Invocation](#invocation) · [Input and order](#input-and-order) · [Backend exchange](#backend-exchange) · [Completion](#completion) · [First reader](#first-reader) · [Geometry](#geometry) · [Checks](#checks) · [Implementation summary](#wedgetomo-implementation-summary)

**Evidence key** — Expand the source blocks for inclusive lines, qualified Python or C++ scope where applicable and literal anchors. A dash denotes a direct text check. Paths are relative to the pin. `P/` expands to `src/tomography_python_programs/`, `A/` to `P/align_tilt_series/` and `J/` to `src/jaz/`. Numeric ranges of evidence IDs include both ends.

## Invocation

**Source interpretation (E01–E09, E100)**. Installation registers `relion_tomo_align_tilt_series` → `tomography_python_programs.align_tilt_series:cli`. Import loads both IMOD callbacks, then AreTomo, before exporting the shared Typer app. The decorators register three case-sensitive subcommands. There is no implicit backend, native C++ dispatch or fallback in this path. CMake's separately named `relion_python_tomo_align_tilt_series` script also imports this app and forwards arguments, with its own error handling. The templates here target the registered command.

Run **one** template per job from the RELION project root where the stored paths resolve. `S` is the input global STAR path, `O` a fresh writable output path. These shell examples use explicit GPU IDs for illustration. Set variables to actual values.

```sh
relion_tomo_align_tilt_series AreTomo --tilt-series-star-file "$S" --output-directory "$O" --sample-thickness-nanometers 150 --gpu 0 --pipeline_control "$O"
relion_tomo_align_tilt_series IMOD:fiducials --tilt-series-star-file "$S" --output-directory "$O" --nominal-fiducial-diameter-nanometers "$D" --pipeline_control "$O"
relion_tomo_align_tilt_series IMOD:patch-tracking --tilt-series-star-file "$S" --output-directory "$O" --patch-size-nanometers "$L" --patch-overlap-percentage "$P" --pipeline_control "$O"
```

| Choice | Effective behavior at this interface |
|---|---|
| Shared (E10–E15, E19, E49) | Both paths are required. Omitting `--tomogram-name` means batch. The optional `--pipeline_control PATH` uses an underscore and defaults to absent. Its presence enables markers in **O**, regardless of the supplied PATH. |
| AreTomo (E10–E11) | Thickness is a float in nm, default 150. Offset correction defaults off. Enable with `--do-tilt-angle-offset-correction` or explicitly disable with `--no-do-tilt-angle-offset-correction`. Repeat `--gpu N` for zero-based integer IDs. The declared default is `None`. See the runtime difference below. |
| IMOD (E12–E15) | The fiducial route requires `D`, a float diameter in nm. Patch tracking requires both `L`, a float size in nm, and `P`, a float percent, e.g. `33.7`. No defaults for these three values. The callbacks impose no physical range checks. |

**Environment (E02–E03, E16–E19, E31–E37)**. Install the pinned Python package and its dependencies in an environment exposing both wrappers, even to run just one route. The project specifies Python ≥3.8, `starfile>=0.5.6`, `yet-another-imod-wrapper>=0.0.9` and unpinned `lil_aretomo`. The code also imports Pydantic. For reproducibility prefer the checkout's Python 3.10 environment pins including Pydantic 1.10.18, Typer 0.9.0 and Click <8.2.0. Record the exact resolved packages. Check `--help` and wrapper availability in that environment. Provision the selected wrapper's working AreTomo or IMOD installation and applicable devices. RELION supplies no native executable path, version gate, shell flags or native status parser in these callbacks. A compatible dependency must implement the [exchange below](#backend-exchange). Native executable discovery and internal formats are outside this contract.

**Runtime observation**. In the [synthetic probes](#checks), Typer 0.9.0 with Click 8.1.8 delivered `gpu_ids=[]` when omitted. Typer 0.17.4 with Click 8.2.1 delivered `None`. Both delivered `[0, 3]` for `--gpu 0 --gpu 3`. Select devices explicitly when that matters. Neither default establishes which device a native program would use.

<details>
<summary>Registration, dispatch and dependencies · E01–E19, E100</summary>

```evidence
E01 pyproject.toml:83-86 | - | [project.scripts] | relion_tomo_align_tilt_series = "tomography_python_programs.align_tilt_series:cli"
E02 pyproject.toml:11-11 | - | requires-python = ">=3.8"
E03 pyproject.toml:25-42 | - | "numpy" | "pandas" | "starfile>=0.5.6" | "mrcfile" | "typer" | "rich" | "einops" | "lil_aretomo" | "yet-another-imod-wrapper>=0.0.9" | "makefun"
E04 A/__init__.py:2-8 | - | from .imod import fiducials_cli | from .imod import patch_tracking_cli | from .aretomo import aretomo_cli | from ._cli import cli
E05 A/imod/__init__.py:1-2 | - | from .cli_fiducials import fiducials_cli | from .cli_patch_tracking import patch_tracking_cli
E06 A/aretomo/__init__.py:1-1 | - | from .cli import aretomo_cli
E07 A/_cli.py:1-3 | - | cli = typer.Typer(name='relion_tomo_align_tilt_series', add_completion=False)
E08 CMakeLists.txt:556-581 | - | python_tomo_align_tilt_series | configure_file( | bin/relion_
E09 scripts/python_tomo_align_tilt_series.in:15-39 | - | @PYTHON_EXE_PATH@ | command -v python | from tomography_python_programs.align_tilt_series import cli; exit(cli()) | "$@" | exit 2
E10 A/aretomo/cli.py:16-25 | aretomo_cli | @cli.command(name='AreTomo') | @relion_pipeline_job | tilt_series_star_file: Path = typer.Option(... | output_directory: Path = typer.Option(... | sample_thickness_nanometers: float = typer.Option(150 | do_tilt_angle_offset_correction: bool = typer.Option(False | tomogram_name: Optional[str] = typer.Option(None | gpu: Optional[List[int]] = typer.Option(None | zero-indexed GPU
E11 A/aretomo/cli.py:27-43 | aretomo_cli | if not tilt_series_star_file.exists() | raise RuntimeError | RlnTiltSeriesSet.from_star_file( | tilt_series_id=tomogram_name | for global_data, tilt_series in tilt_series_set | align_single_tilt_series( | global_data['rlnTomoTiltSeriesPixelSize'] | sample_thickness_nanometers=sample_thickness_nanometers | tilt_angle_offset_correction=do_tilt_angle_offset_correction | gpu_ids=gpu | job_directory=output_directory
E12 A/imod/cli_fiducials.py:17-24 | fiducials_cli | @cli.command(name='IMOD:fiducials') | @relion_pipeline_job | tilt_series_star_file: Path = typer.Option(... | output_directory: Path = typer.Option(... | nominal_fiducial_diameter_nanometers: float = typer.Option(... | tomogram_name: Optional[str] = typer.Option(None
E13 A/imod/cli_fiducials.py:26-49 | fiducials_cli | if not tilt_series_star_file.exists() | raise RuntimeError | RlnTiltSeriesSet.from_star_file( | tilt_series_id=tomogram_name | for global_data, tilt_series in tilt_series_set | aligned_tilt_series_star_file.exists() | continue | align_single_tilt_series( | global_data['rlnTomoTiltSeriesPixelSize'] | alignment_function=align_tilt_series_using_fiducials | 'fiducial_size': nominal_fiducial_diameter_nanometers | 'skip_if_completed': True | output_directory=output_directory
E14 A/imod/cli_patch_tracking.py:17-25 | patch_tracking_cli | @cli.command(name='IMOD:patch-tracking') | @relion_pipeline_job | tilt_series_star_file: Path = typer.Option(... | output_directory: Path = typer.Option(... | patch_size_nanometers: float = typer.Option(...) | patch_overlap_percentage: float = typer.Option(...) | tomogram_name: Optional[str] = typer.Option(None)
E15 A/imod/cli_patch_tracking.py:36-54 | patch_tracking_cli | if not tilt_series_star_file.exists() | raise RuntimeError | RlnTiltSeriesSet.from_star_file( | tilt_series_id=tomogram_name | for global_data, tilt_series in tilt_series_set | align_single_tilt_series( | global_data['rlnTomoTiltSeriesPixelSize'] | alignment_function=align_tilt_series_using_patch_tracking | 'patch_size': int(patch_size_nanometers * 10) | 'patch_overlap_percentage': patch_overlap_percentage | 'skip_if_completed': True | output_directory=output_directory
E16 environment.yml:5-13 | - | python=3.10 | mrcfile==1.4.3 | starfile>=0.5.6
E17 environment.yml:19-31 | - | pydantic==1.10.18 | typer==0.9.0 | click<8.2.0 | numpy==1.26.1
E18 P/_metadata_models/relion/tilt_series_set.py:5-11 | - | import starfile | from pydantic import BaseModel, validator | from .tilt_series import RlnTiltSeries
E19 P/_utils/relion.py:46-51 | - | PIPELINE_CONTROL_KEYWORD_ARGUMENT = inspect.Parameter( | 'pipeline_control' | default=typer.Option(None, '--pipeline_control') | annotation=Path
E100 A/aretomo/cli.py:7-13 | - | from .align_tilt_series import align_single_tilt_series | from .._cli import cli | from .._job_utils import write_global_output | from ..._utils.relion import relion_pipeline_job | console = Console(record=True)
```

</details>

## Input and order

**Source interpretation (E11, E13, E15, E20–E30, E48–E49)**. After CLI parsing, the pipeline decorator creates `O`. Each callback checks that `S` exists, loads the selected metadata, then iterates serially. Batch loading eagerly opens **all** referenced series STARs before any alignment. The code passes stored paths through as read. Relative paths in nested tables and output references therefore depend on the process working directory. Use consistent project-relative paths or absolute paths. No rebasing relative to the containing STAR occurs here. Apply the [path and STAR token rules](#first-reader) to the input and sorted output, including job directories, IDs and retained fields.

| Artifact | Required at the alignment boundary | Association and recommended validation |
|---|---|---|
| `S` | STAR `data_global` loop, one row per series. String `rlnTomoName` = `T`, `rlnTomoTiltSeriesStarFile` pointing to a series STAR, `rlnTomoTiltSeriesPixelSize` = `p` in Å per supplied image pixel. | Keep IDs as strings including leading zeros. Require unique, nonempty, path-safe single components that remain distinct on the target filesystem. Preserve the original row and pointer. The model indexes on name and drops the input pointer column. |
| Series STAR | One nonempty `data_T` loop whose block name matches the referencing `T`. One row per **included** tilt. `rlnMicrographName`, numeric `rlnTomoNominalStageTiltAngle` and `rlnTomoNominalTiltAxisAngle`. Carry `rlnMicrographPreExposure` and the [reader prerequisites](#first-reader) through. | The loader takes the first key as name and reads again expecting a single DataFrame. Iteration joins by that block name. An absent key can fail, while a swapped pointer to another valid key can silently select the wrong series. Verify file-to-name correspondence before invoking. |
| Micrographs | Use one real 2D `.mrc` per tilt, equal dimensions, preferably mode 2 float32. Check readability by both `mrcfile.read` and the C++ image reader. | Require standard image axes, one consistent scale `p` and finite data. No header-based scale correction, pixel reorientation, row exclusion or replacement of missing frames occurs in these wrappers. |

**Selection trap (E20–E26)**. For a unique `--tomogram-name T`, `.loc[T]` reduces the table to a Series. The file is read, then `RlnTiltSeriesSet` requires a DataFrame. In both probes all three callbacks failed with `ValidationError` before dispatch. An unknown key fails at selection. The guarded writers would omit the global output for a named run if the callback reached them (E40–E42). To request one series supply a separate one-row `data_global` and omit the selector. Do not duplicate names as a workaround.

**Tilt permutation (E27–E30)**. Let `π` list the original row indices in ascending nominal stage angle. Both routes stack the corresponding MRC arrays on a new leading dimension, `[tilt, y, x]`, and pass the ordered angle Series with its retained labels. The nominal axis comes from `[0]`, **label zero**, normally the first input row, even after sorting. Require one consistent axis per series. No tie breaker is requested. Reject ambiguous ties unless a reliable order has been established. Keep a manifest of original row, image identity, any movie index, exposure and sorted position. A tilt omitted upstream never enters this list. A row still present is processed even if another column flags it. Save exclusions separately and do not insert placeholder frames.

**Units**. Pass both nominal angles unchanged in degrees. The pinned example pairs nominal stage values near `0, +3, −3` with fitted `9.02, 12.02, 6.02` and nominal axis `85` with fitted Z near `85.27`. The corresponding first matrix entry of the third row is approximately `−sin(9.02°) = −0.156779`. Together with the degree-based [reader](#geometry), this supports the scale. It does not establish a universal offset, a required axis flip or a native command convention (E72–E74, E92).

<details>
<summary>Metadata, identity and ordering · E20–E30</summary>

```evidence
E20 P/_metadata_models/relion/tilt_series_set.py:14-19 | RlnTiltSeriesSet | class RlnTiltSeriesSet(BaseModel) | global_data: pd.DataFrame | tilt_series: List[RlnTiltSeries]
E21 P/_metadata_models/relion/tilt_series_set.py:21-23 | RlnTiltSeriesSet._index_on_tilt_series_id | @validator('global_data') | set_index('rlnTomoName', drop=False)
E22 P/_metadata_models/relion/tilt_series_set.py:25-27 | RlnTiltSeriesSet._drop_tilt_series_star_file_column | drop(columns=['rlnTomoTiltSeriesStarFile'])
E23 P/_metadata_models/relion/tilt_series_set.py:33-44 | RlnTiltSeriesSet.from_star_file | starfile.read(filename, always_dict=True, parse_as_string=['rlnTomoName']) | star['global'].set_index('rlnTomoName', drop=False) | global_df.loc[tilt_series_id] | RlnTiltSeries.from_star_file(tilt_series_star_file)
E24 P/_metadata_models/relion/tilt_series_set.py:45-51 | RlnTiltSeriesSet.from_star_file | RlnTiltSeries.from_star_file(tilt_series_star_file) | in global_df['rlnTomoTiltSeriesStarFile'] | return cls(global_data=global_df, tilt_series=tilt_series)
E25 P/_metadata_models/relion/tilt_series.py:8-19 | RlnTiltSeries | class RlnTiltSeries(BaseModel) | name: str | data: pd.DataFrame
E26 P/_metadata_models/relion/tilt_series.py:15-19 | RlnTiltSeries.from_star_file | starfile.read(filename, always_dict=True | list(star.keys())[0] | cls(name=tilt_series_id, data=starfile.read(filename, parse_as_string=['rlnTomoName']))
E27 P/_metadata_models/relion/tilt_series_set.py:94-96 | RlnTiltSeriesSet.__iter__ | self.global_data.loc[tilt_series.name] | tilt_series in self.tilt_series
E28 A/_job_utils.py:14-22 | create_alignment_job_directories | output_directory / 'external' / tilt_series_id | output_directory / 'tilt_series' | mkdir(parents=True, exist_ok=True) | return alignment_directory, metadata_directory
E29 A/aretomo/align_tilt_series.py:34-54 | align_single_tilt_series | error_console = Console(stderr=True | create_alignment_job_directories(job_directory, tilt_series.name) | tilt_series.data.sort_values( | by='rlnTomoNominalStageTiltAngle', ascending=True | np.stack([mrcfile.read(f) | for f in df['rlnMicrographName'] | tilt_angles=df['rlnTomoNominalStageTiltAngle'] | nominal_rotation_angle=df['rlnTomoNominalTiltAxisAngle'][0]
E30 A/imod/align_tilt_series.py:32-54 | align_single_tilt_series | error_console = Console(stderr=True | create_alignment_job_directories(output_directory, tilt_series.name) | tilt_series.data.sort_values(by='rlnTomoNominalStageTiltAngle', ascending=True) | np.stack([mrcfile.read(f) for f in df['rlnMicrographName']]) | tilt_angles=df['rlnTomoNominalStageTiltAngle'] | nominal_rotation_angle=df['rlnTomoNominalTiltAxisAngle'][0]
```

</details>

## Backend exchange

**Source interpretation (E10–E15, E28–E39, E101–E103)**. For each dispatched series RELION creates `O/external/T/` and `O/tilt_series/`. It calls a Python function with `tilt_series=stack`, `tilt_angles=ordered nominal Series`, `pixel_size=p`, `nominal_rotation_angle=axis at label 0`, `basename=T`, `output_directory=O/external/T` and `skip_if_completed=True`. The last value requests dependency-level reuse. The conditions for actual reuse are private to that dependency.

| Route and callable | Additional keyword arguments supplied by RELION | Required returned interface |
|---|---|---|
| AreTomo → `lil_aretomo.align_tilt_series` | `sample_thickness_nanometers` unchanged, `do_local_alignments=False`, `correct_tilt_angle_offset` from the flag, `output_pixel_size=20`, `gpu_ids` as above. | `aln_file` readable by `lil_aretomo.utils.read_aln` twice. Requires ordered `TILT, ROT, TX, TY`. |
| IMOD:fiducials → `yet_another_imod_wrapper.align_tilt_series_using_fiducials` | `fiducial_size=D` unchanged in nm. | Same IMOD result contract as patch tracking. |
| IMOD:patch-tracking → `yet_another_imod_wrapper.align_tilt_series_using_patch_tracking` | `patch_size=int(L * 10)`, nm to integer Å scale, truncating toward zero after floating multiplication. `patch_overlap_percentage=P` unchanged, no division by 100. | IMOD output exposes `align_log_file`, `tlt_file` and `xf_file` for the imported helpers. |

**Conversion into the five STAR fields (E36–E39, E43–E44)**. For ordered position `k` take the corresponding parsed values. With the required unlabeled NumPy arrays below, assignments are positional into the sorted DataFrame, replacing existing columns of the same name. RELION does not join on backend IDs or return to input row order. A labeled IMOD shift result can change this association.

| Target | AreTomo | Both IMOD routes |
|---|---|---|
| `rlnTomoXTilt` (°) | 0 | 0 |
| `rlnTomoYTilt` (°) | `TILT[k]` directly, including any delegated correction | `read_tlt(tlt_file)[k] − δ` if `get_tilt_angle_offset(align_log_file)` gives `δ`. Omit subtraction for `None`. |
| `rlnTomoZRot` (°) | `ROT[k]` directly | Obtain `a = get_input_tilt_axis_rotation_angle(align_log_file)`. Use `XF.from_file(xf_file, initial_tilt_axis_rotation_angle=a).in_plane_rotations[k]`. No further addition of `a`. |
| `rlnTomoXShiftAngst`, `rlnTomoYShiftAngst` (Å) | `p × (TX[k], TY[k])` | A separate `XF.from_file(xf_file)` **without** the initial angle supplies `specimen_shifts[k]` in pixels. Multiply both components by `p`. |

**Contract limits**. These are the units and ordering RELION expects from parsed values. The code contains no extra sign change, inversion, row resampling or multiplication by a bin factor. The fixed `20` is an AreTomo wrapper argument only. It never substitutes for `p` in the writer or reader. For `N` included rows, require `N` ordered rotations in degrees and an `N×2` array of XY shifts in the supplied image grid. Raw XF coefficients are not the parsed shifts. Paths to intermediate results come from the returned objects. Do not invent filenames, parse native commands, or infer backend versions from them. WedgeTomo reads the final STARs and preserves their referenced images for this handoff. Keep the external directories for provenance.

**Provider preconditions (E30, E36–E39, E43–E44)**. Verify these properties at the provider boundary before scaling or assignment, or require equivalent per-run evidence. A final STAR cannot recover the original shapes, labels, or arithmetic. Reject an integration without those guarantees.

- **All routes** require real finite values in the stack's order. Use an ordinary, unlabeled `float64` NumPy shift array of shape `(N,2)` at multiplication, or demonstrate equivalent safe, positional arithmetic. Verify products stay representable. Check the serialized shift pair for each image against the independent float64 product of its parsed shift and input `p`. Verify the reread pair divided by the serialized `p` still gives the expected pixel shift within the required accuracy. Reject unacceptable precision loss, even when all values are finite. A Python type annotation alone enforces none of this.
- **AreTomo** needs the same `N` rows on both reads with unique columns. The code converts the TX, TY selection to a NumPy array without specifying a dtype. Ensure those columns deliver safe floating values.
- **IMOD** needs ordered `read_tlt` and `in_plane_rotations` vectors of shape `(N,)`. Require writable, sufficiently precise floating tilt data when applying a finite scalar offset. The subtraction is in place. The shift helper passes `specimen_shifts` through unchanged. Require the array itself, without pandas labels.

**Runtime checks on scaling and association**. Neither route forces floating shift multiplication. For integer STAR `p=4` and `int8` shifts `(42,37)`, all three commands succeeded in both test environments. The NumPy 1.26.1 environment wrote `(−88,−108)` Å through overflow, the NumPy 2.4.6 environment wrote `(168,148)` Å, and `float64` inputs gave the latter in both. On both IMOD routes a shift DataFrame indexed `[0,1,2]` instead aligned by labels against the sorted index `[1,2,0]`. For the example below, `1.mrc` got row label 1's `(−10,7.5)` Å instead of position 0's `(8.75,−3.125)` Å. Shape and finite-value checks alone miss both errors.

**Worked tilt and runtime observation**. With `T=001`, `p=2.5`, image order `0.mrc, 1.mrc, 2.mrc`, angles `31, −27, 3` and pre-exposures `0, 3, 5`, the probes observed `π=[1,2,0]`. The deliberately inconsistent test axes `[41,90,15]` distinguish label zero (`41`) from first sorted (`90`). Reject this inconsistency in production. Original row 1 becomes frame 0, retaining `1.mrc` and exposure 3. The first mock AreTomo row `(TILT,ROT,TX,TY)=(−25,37,3.5,−1.25)` gives `(0,−25,37,8.75,−3.125)`. IMOD's mock `−23.5−1.5=−25`, log axis `67.5`, parsed Z `37` and separate shift pair give the same result. With no offset the Y angle stays `−23.5`. The callbacks passed `8.5` nm as `8.5`, `13.79` nm as `137` and `33.7` percent as `33.7`. Output rows 1 and 2 carry `2.mrc` and `0.mrc`. An equal-length backend permutation can therefore misassign results silently. Qualify the provider's ordering independently before accepting a new version.

<details>
<summary>Imports, calls and parsed results · E31–E39, E101–E103</summary>

```evidence
E31 A/aretomo/align_tilt_series.py:6-12 | - | from lil_aretomo import align_tilt_series as align_tilt_series_with_aretomo | from .utils import get_specimen_shifts, get_xyz_extrinsic_euler_angles
E32 A/aretomo/align_tilt_series.py:46-61 | align_single_tilt_series | aretomo_output = align_tilt_series_with_aretomo( | pixel_size=pixel_spacing_angstroms | basename=tilt_series.name | output_directory=aretomo_directory | sample_thickness_nanometers=sample_thickness_nanometers | do_local_alignments=False | correct_tilt_angle_offset=tilt_angle_offset_correction | output_pixel_size=20 | gpu_ids=gpu_ids | skip_if_completed=True
E33 A/imod/cli_fiducials.py:5-12 | - | from yet_another_imod_wrapper import align_tilt_series_using_fiducials | from .align_tilt_series import align_single_tilt_series | from .._cli import cli
E34 A/imod/cli_patch_tracking.py:5-12 | - | from yet_another_imod_wrapper import align_tilt_series_using_patch_tracking | from .align_tilt_series import align_single_tilt_series | from .._cli import cli
E35 A/imod/align_tilt_series.py:45-54 | align_single_tilt_series | etomo_output = alignment_function( | pixel_size=pixel_spacing_angstroms | basename=tilt_series.name | output_directory=imod_directory | **alignment_function_kwargs
E36 A/aretomo/utils.py:8-11 | get_specimen_shifts | def get_specimen_shifts( | df = read_aln(aln_file) | np.array(df[['TX', 'TY']])
E37 A/aretomo/utils.py:14-22 | get_xyz_extrinsic_euler_angles | df = read_aln(aln_file) | n_images = len(df) | euler_angles[:, 0] = 0 | euler_angles[:, 1] = df['TILT'] | euler_angles[:, 2] = df['ROT']
E38 A/imod/_utils.py:9-16 | get_specimen_shifts | def get_specimen_shifts( | xf = XF.from_file(etomo_output.xf_file) | return xf.specimen_shifts
E39 A/imod/_utils.py:19-34 | get_xyz_extrinsic_euler_angles | in_plane_rotation = get_input_tilt_axis_rotation_angle( | etomo_output.align_log_file | XF.from_file(etomo_output.xf_file, initial_tilt_axis_rotation_angle=in_plane_rotation) | read_tlt(etomo_output.tlt_file) | get_tilt_angle_offset(etomo_output.align_log_file) | if tilt_angle_offset is not None: | tilt_angles -= tilt_angle_offset | euler_angles[:, 0] = 0 | euler_angles[:, 1] = tilt_angles | euler_angles[:, 2] = xf.in_plane_rotations
E101 A/aretomo/utils.py:5-5 | - | from lil_aretomo.utils import read_aln
E102 A/imod/_utils.py:3-6 | - | from yet_another_imod_wrapper.utils.etomo | EtomoOutput, get_tilt_angle_offset, get_input_tilt_axis_rotation_angle | from yet_another_imod_wrapper.utils.xf import XF | from yet_another_imod_wrapper.utils.io import read_tlt
E103 A/imod/align_tilt_series.py:8-12 | - | create_alignment_job_directories | from ._utils import get_xyz_extrinsic_euler_angles, get_specimen_shifts | from ..._metadata_models.relion.tilt_series import RlnTiltSeries
```

</details>

## Completion

**Source interpretation (E13, E19, E28–E30, E40–E52, E104–E106)**. Output artifacts serve different purposes.

| Artifact under `O` | Creation and significance |
|---|---|
| `tilt_series/T.star` | Overwritten on a successful per-series write. One `data_T` table, sorted rows with the five output columns and other input columns carried with each row. Values may be reformatted on serialization. No aligned MRC is substituted. |
| `aligned_tilt_series.star` | Batch finalization rebuilds `rlnTomoTiltSeriesStarFile` as `O/tilt_series/T.star` and retains global rows **only by existence** of those paths, in global order. Other global metadata carries through except for directive handling. Empty or partial output is possible. |
| `external/T/T.edf` | A candidate reference, never a completion requirement here. RELION synthesizes `rlnEtomoDirectiveFile` for all rows on all routes. If **any** candidate exists before filtering, the column survives even for missing paths. Otherwise it is dropped, including any previous values. Check each file separately. |
| `log.html`, `log.txt` | Written after callback processing by its recording console. Separate per-series consoles include errors on stderr. Capture process stdout and stderr too. |
| `RELION_JOB_EXIT_SUCCESS` or `RELION_JOB_EXIT_FAILURE` | Empty files enabled by `--pipeline_control`. Normal callback return triggers success. A propagated exception inside the decorator's try block triggers failure and is re-raised. Directory creation precedes that try. Import, parsing, setup or hard termination may leave no marker. Neither marker clears an older opposite marker. |

**Where failures go**. Fiducials alone skips a series when its destination STAR already exists, after loading metadata and before opening MRCs. AreTomo and patch tracking still enter the per-series path. All three request dependency reuse. Creation of the series directories and sorting occur outside the local try. Inside it, only `RuntimeError` is caught and logged, including errors during stacking, dispatch, conversion or writing. Iteration can continue. Other exceptions can terminate the job before global output and final logs, leaving earlier per-series files. There is no callback invocation of the defined abort helper (E53). No explicit length or identity validation precedes the array assignments.

**Runtime observations**. A simulated `RuntimeError` for every series on AreTomo returned normally with a success marker and no series in the fresh global file. On a fresh two-series fiducial run, only the second survived. A synthetic EDF for the failed first series caused the second row to point to a nonexistent EDF. On reuse, fiducials skipped the old STAR and the other two routes retained it after errors. Returning two AreTomo rows for three inputs caused a `ValueError`. Removing one MRC caused `FileNotFoundError` on patch tracking before the dependency call. These two failures produced failure markers and no new global STAR. A run without pipeline control wrote no marker.

**Silent partial IMOD results observed**. In both test environments and both IMOD routes, a single parsed Z rotation `[37]` filled three Z values. Independently a flat shift pair `[3.5,−1.25]` filled three identical `(8.75,−3.125)` Å rows. Both runs wrote complete-looking STARs and success markers. A `(1,2)` array instead raised `ValueError`, and integer tilt data with a `1.5°` offset raised `UFuncTypeError`. Identical legitimate values can look exactly like broadcast data. Enforce [shape, dtype and positional checks](#backend-exchange) independently of STAR validation.

**Acceptance policy**. Use a new directory per attempt. Require zero process status and, when enabled, a fresh success marker alone. Parse the output bundle and require exactly the requested names, no duplicate, extra or missing rows, correct block and path per name, matching original image identities in sorted order, preserved exposure and coordinate metadata, positive usable scale, and five finite numeric results per tilt with zero X tilt. Compare values allowing for serialization precision. Reject stale, unreadable, empty, mismatched or partial bundles. Preserve failed artifacts for diagnosis. Result count alone cannot validate backend row identity or detect every silently reused result.

<details>
<summary>Writers, skip and status paths · E40–E53, E104–E106</summary>

```evidence
E40 A/aretomo/cli.py:44-51 | aretomo_cli | if tomogram_name is None: | write_global_output( | console.save_html(str(output_directory / 'log.html') | console.save_text(str(output_directory / 'log.txt')
E41 A/imod/cli_fiducials.py:50-57 | fiducials_cli | if tomogram_name is None: | write_global_output( | console.save_html(str(output_directory / 'log.html') | console.save_text(str(output_directory / 'log.txt')
E42 A/imod/cli_patch_tracking.py:55-62 | patch_tracking_cli | if tomogram_name is None: | write_global_output( | console.save_html(str(output_directory / 'log.html') | console.save_text(str(output_directory / 'log.txt')
E43 A/aretomo/align_tilt_series.py:63-74 | align_single_tilt_series | df[['rlnTomoXTilt', 'rlnTomoYTilt', 'rlnTomoZRot']] | get_xyz_extrinsic_euler_angles(aretomo_output.aln_file) | df[['rlnTomoXShiftAngst', 'rlnTomoYShiftAngst']] | get_specimen_shifts(aretomo_output.aln_file) * | pixel_spacing_angstroms | RlnTiltSeries(name=tilt_series.name, data=df).write_star_file( | metadata_directory / f'{tilt_series.name}.star' | except RuntimeError as e: | error_console.log(
E44 A/imod/align_tilt_series.py:56-65 | align_single_tilt_series | df[['rlnTomoXTilt', 'rlnTomoYTilt', 'rlnTomoZRot']] = get_xyz_extrinsic_euler_angles( | df[['rlnTomoXShiftAngst', 'rlnTomoYShiftAngst']] = get_specimen_shifts( | etomo_output) * pixel_spacing_angstroms | RlnTiltSeries(name=tilt_series.name, data=df).write_star_file( | metadata_directory / f'{tilt_series.name}.star' | except RuntimeError as e: | error_console.log(
E45 P/_metadata_models/relion/tilt_series.py:21-22 | RlnTiltSeries.write_star_file | starfile.write({self.name: self.data}, filename, overwrite=True)
E46 A/_job_utils.py:69-87 | write_global_output | df = input_tilt_series_set.global_data | df['rlnTomoTiltSeriesStarFile'] | job_directory / 'tilt_series' / f'{tilt_series_id}.star' | df['rlnEtomoDirectiveFile'] | job_directory / 'external' / tilt_series_id / f'{tilt_series_id}.edf' | any(df['rlnEtomoDirectiveFile'].apply(lambda x: Path(x).exists())) | drop(columns=['rlnEtomoDirectiveFile'])
E47 A/_job_utils.py:89-91 | write_global_output | df[df['rlnTomoTiltSeriesStarFile'].apply(lambda x: x.exists())] | starfile.write({'global': df}, job_directory / 'aligned_tilt_series.star', overwrite=True)
E48 P/_utils/relion.py:54-68 | relion_pipeline_job | inspect.signature(func) | makefun.add_signature_parameters( | last=[PIPELINE_CONTROL_KEYWORD_ARGUMENT] | @makefun.wraps(func, new_sig=new_signature)
E49 P/_utils/relion.py:68-81 | relion_pipeline_job.pipeline_job | kwargs.get('output_directory', None) | job_directory.mkdir(parents=True, exist_ok=True) | try: | pipeline_directory = kwargs.pop(PIPELINE_CONTROL_KEYWORD_ARGUMENT.name) | func(*args, **kwargs) | pipeline_directory is not None | write_job_success_file(job_directory) | except BaseException: | write_job_failure_file(job_directory) | raise
E50 P/_utils/relion.py:8-11 | - | from .file import write_empty_file | JOB_SUCCESS_FILENAME = 'RELION_JOB_EXIT_SUCCESS' | JOB_FAILURE_FILENAME = 'RELION_JOB_EXIT_FAILURE'
E51 P/_utils/relion.py:16-19 | write_job_success_file | job_directory / JOB_SUCCESS_FILENAME | write_empty_file(output_file)
E52 P/_utils/file.py:13-14 | write_empty_file | open(filename, mode='w').close()
E53 P/_utils/relion.py:40-43 | abort_job_if_necessary | _check_for_abort_job_now_file(job_directory) | _write_job_aborted_file(job_directory)
E104 P/_utils/relion.py:22-25 | write_job_failure_file | job_directory / JOB_FAILURE_FILENAME | write_empty_file(output_file)
E105 A/imod/cli_fiducials.py:8-14 | - | from .._job_utils import write_global_output | from ..._utils.relion import relion_pipeline_job | console = Console(record=True)
E106 A/imod/cli_patch_tracking.py:8-14 | - | from .._job_utils import write_global_output | from ..._utils.relion import relion_pipeline_job | console = Console(record=True)
```

</details>

## First reader

**Source interpretation**. Acceptance as an alignment job, as a STAR set and as usable projection geometry are distinct. The first two can succeed without the third.

1. **Open the set (E54–E55, E75–E76)**. `TomogramSet::read` reads `global`, returns false for zero objects and requires `rlnTomoName`. With `rlnTomoTiltSeriesStarFile` present, it opens that path and reads the table named by `T`. It errors for zero rows or a missing `rlnMicrographPreExposure` label (e⁻/Å²). The old combined-file fallback is outside the writer's format.
2. **Load ordinary per-image geometry (E56–E61, E68–E71, E77–E81, E84)**. For `TomogramSet::loadTomogram` with default size options supply global `rlnTomoSizeX`, `rlnTomoSizeY`, `rlnTomoSizeZ` in bin-1 pixels, or pass all three dimensions at load time. Preserve global `rlnTomoHand`, `rlnTomoTiltSeriesPixelSize`, `rlnVoltage` (kV), `rlnSphericalAberration` (mm), `rlnAmplitudeContrast` (fraction) and per-tilt `rlnDefocusU`, `rlnDefocusV` (Å), `rlnDefocusAngle` (°) and pre-exposure. These fields are not generated by alignment. The default image path reads at least the first `rlnMicrographName` header, even when skipping pixel data. Actual image loading enforces common dimensions. Table row `f` indexes image and matrix `f`. Sorting dose produces a separate sequence. Retain `rlnTomoImportFractionalDose` if present. Its fallback indexes the two least-exposed frames, so reject a singleton without it.
3. **Select the matrix (E62–E65, E78, E82)**. Without a complete legacy matrix, Y, Z and both shifts enable the new path. X defaults to 0 if absent. This writer supplies all five. If all four `rlnTomoProjX`, `rlnTomoProjY`, `rlnTomoProjZ` and `rlnTomoProjW` columns exist, the reader copies their rows first and **bypasses** the new fields. The Python writer does not remove those input columns. The pinned example actually contains both representations (E72). Reject conflicting input or stage a clean copy without legacy columns, retaining the original separately. Do not trust a warning about conversion as evidence that new angles won.
4. **Guard other conflicting inputs (E58, E61, E66–E67, E75, E78, E83)**. Global `rlnTomoTiltSeriesName` selects a stack and `rlnTomoFrameCount` instead of the individual MRC order. An old stack can disagree with the newly sorted rows. Both `rlnTomoDeformationGridSizeX` and `rlnTomoDeformationGridSizeY` activate a deformation path with its own type and coefficients. Reject these mixed inputs for the simple handoff unless separately reconciled. Preserve originals. The projection below is the undeformed one.

**Common file conventions (E54–E55, E59–E60, E112–E124)**. Use plain POSIX paths and unambiguous IDs. As a conservative convention start each component with an ASCII letter or digit, followed only by ASCII letters, digits, `_`, `-` or `.`. Also enforce the STAR token checks below. Avoid special syntax even in parent directories. The C++ table reader strips the suffix from the **last colon** before opening the file. For example, a synthetic Python run wrote `IMOD:patch/tilt_series/001.star` successfully. C++ reduces that path to `IMOD`. Keep the colon in the CLI subcommand only. The image reader can interpret numeric `index@` prefixes as one-based stack selections, `:` as a format override, `#` as raw format and `%` as a truncation point. The Python route passes a literal filename. Use one plain uncompressed `.mrc` per tilt with standard XYZ axes, `nz=1` and real float32 pixels (mode 2) as a common input. This is a conservative subset. Python read a finite complex mode 4 fixture, but the C++ header parser rejects modes 3 and 4 even before pixel loading.

**STAR tokens (E23–E26, E45–E47, E129–E131)**. Use LF newlines. Check every possible first field of every loop row, especially global IDs, image paths and retained columns. A row can become first after sorting or filtering. The C++ loop reader consumes leading `_` lines as additional labels and skips comment lines in the header. A consumed row can cause subsequent field counts to fail. Avoid STAR control prefixes in string values, including `_`, `#`, `;` and, conservatively, `data_`, `loop_`, `save_`, `stop_` and `global_` regardless of case. Reject ambiguous null tokens. Use stable aliases such as `T001` and `frames/T001/m001.mrc` where necessary. Keep the reversible map, update the matching block name and paths, and verify round trips of input and output against the intended IDs and row values. In both environments all three callbacks succeeded when `_1.mrc` sorted to the first data line, yet reading that result raised `ValueError`. In a separate first-field test `data_1.mrc` raised `TypeError` on reread.

**CTF validity (E61, E68, E110, E125–E128, E132–E137)**. The loader copies the global optics into each frame's CTF and always calls `CTF::initialise`. Check the serialized STAR values after conversion to the target reader's CPU `RFLOAT`. Require finite values and positive kV for the wavelength calculation. The explicit guards reject `rlnAmplitudeContrast` outside `[0,1]` and reject a frame when **all four** magnitudes of `rlnDefocusU`, `rlnDefocusV`, `rlnAmplitudeContrast` and `rlnSphericalAberration` are below the double literal `1e−6`. Compare Cs in mm. CPU double precision is the CMake default. With `DoublePrec_CPU` off, `RELION_SINGLE_PRECISION` makes the CTF fields floats. In the compiled guard test a lone magnitude of `1e−6` passes in double but rounds to about `9.999999975×10⁻⁷` in float and fails. Compare the rounded values against the original double constant. If target precision is unknown, check both. A successful STAR read alone does not ensure CTF validity.

<details>
<summary>First reader, label mappings and pinned example · E54–E83, E112–E137</summary>

```evidence
E54 J/tomography/tomogram_set.cpp:26-44 | TomogramSet::read | globalTable.read(filename, "global") | if (tc == 0) return false | !globalTable.containsLabel(EMDL_TOMO_NAME) | !globalTable.containsLabel(EMDL_TOMO_TILT_SERIES_STARFILE)
E55 J/tomography/tomogram_set.cpp:79-99 | TomogramSet::read | globalTable.getString(EMDL_TOMO_NAME, t) | globalTable.getString(EMDL_TOMO_TILT_SERIES_STARFILE, t) | tomogramTables[t].read(fn_star, name) | numberOfObjects() == 0 | containsLabel(EMDL_MICROGRAPH_PRE_EXPOSURE) | return true
E56 J/tomography/tomogram_set.h:13-30 | - | class TomogramSet | bool read(FileName filename, bool verbose = true) | Tomogram loadTomogram(int index, bool loadImageData, bool loadEvenFrames = false, bool loadOddFrames = false, int w0 = -999, int h0 =-999, int d0 = -999, bool ignore_tomo_size = false)
E57 J/tomography/tomogram_set.cpp:153-181 | TomogramSet::loadTomogram | _w0 != -999 && _h0 != -999 && _d0 != -999 | EMDL_TOMO_SIZE_X | EMDL_TOMO_SIZE_Y | EMDL_TOMO_SIZE_Z | else if (!ignore_tomo_size)
E58 J/tomography/tomogram_set.cpp:191-214 | TomogramSet::loadTomogram | globalTable.containsLabel(EMDL_TOMO_TILT_SERIES_NAME) | getValueSafely(EMDL_TOMO_FRAME_COUNT | out.stack.read(out.tiltSeriesFilename) | ImageFileHelper::getSize(out.tiltSeriesFilename)
E59 J/tomography/tomogram_set.cpp:224-266 | TomogramSet::loadTomogram | out.frameCount = m.numberOfObjects() | m.getValueSafely(EMDL_MICROGRAPH_NAME, fn_img, 0) | I.read(fn_img,false) | stackSize.x = XSIZE(I()) | stackSize.y = YSIZE(I())
E60 J/tomography/tomogram_set.cpp:268-307 | TomogramSet::loadTomogram | if (loadImageData) | m.getValueSafely(EMDL_MICROGRAPH_NAME, fn_img, f) | I2.read(fn_img) | XSIZE(I2()) != stackSize.x | YSIZE(I2()) != stackSize.y | myStack().setSlice(f, I2()) | out.stack.xdim = stackSize.x
E61 J/tomography/tomogram_set.cpp:312-338 | TomogramSet::loadTomogram | out.centre = d3Vector(out.w0/2.0, out.h0/2.0, out.d0/2.0) | getValueSafely(EMDL_TOMO_HANDEDNESS | getValue(EMDL_TOMO_TILT_SERIES_PIXEL_SIZE, out.optics.pixelSize | out.optics.pixelSize = -999. | getValueSafely(EMDL_CTF_VOLTAGE | getValueSafely(EMDL_CTF_CS | getValueSafely(EMDL_CTF_Q0 | EMDL_TOMO_DEFORMATION_GRID_SIZE_X | EMDL_TOMO_DEFORMATION_GRID_SIZE_Y | EMDL_TOMO_DEFORMATION_TYPE
E62 J/tomography/tomogram_set.cpp:351-359 | TomogramSet::loadTomogram | out.hasMatrices = | EMDL_TOMO_YTILT | EMDL_TOMO_ZROT | EMDL_TOMO_XSHIFT_ANGST | EMDL_TOMO_YSHIFT_ANGST | bool has_old_matrix = | EMDL_TOMO_PROJECTION_X | EMDL_TOMO_PROJECTION_Y | EMDL_TOMO_PROJECTION_Z | EMDL_TOMO_PROJECTION_W
E63 J/tomography/tomogram_set.cpp:360-389 | TomogramSet::loadTomogram | converting them now | if (has_old_matrix) | d4Matrix& P = out.projectionMatrices[f] | m.getValueSafely(rows[i], vals, f) | P(i,j) = vals[j]
E64 J/tomography/tomogram_set.cpp:390-401 | TomogramSet::loadTomogram | else if (out.hasMatrices) | m.containsLabel(EMDL_TOMO_XTILT) | xtilt = 0. | getValueSafely(EMDL_TOMO_YTILT, ytilt, f) | getValueSafely(EMDL_TOMO_ZROT, zrot, f)
E65 J/tomography/tomogram_set.cpp:402-405 | TomogramSet::loadTomogram | getValueSafely(EMDL_TOMO_XSHIFT_ANGST, xshift_angst, f) | getValueSafely(EMDL_TOMO_YSHIFT_ANGST, yshift_angst, f) | out.setProjectionMatrix(f, xtilt, ytilt, zrot, xshift_angst, yshift_angst)
E66 J/tomography/tomogram_set.cpp:450-469 | TomogramSet::loadTomogram | out.hasDeformations && m.containsLabel(EMDL_TOMO_DEFORMATION_COEFFICIENTS) | out.imageDeformations[f]
E67 J/tomography/tomogram.cpp:119-131 | Tomogram::projectPoint | (projectionMatrices[frame] * d4Vector(p)).xy() | if (hasDeformations) | imageDeformations[frame]->apply(pl) | return pl
E68 J/tomography/tomogram_set.cpp:409-413 | TomogramSet::loadTomogram | m.getValueSafely(EMDL_CTF_DEFOCUSU | m.getValueSafely(EMDL_CTF_DEFOCUSV | m.getValueSafely(EMDL_CTF_DEFOCUS_ANGLE
E69 J/tomography/tomogram_set.cpp:446-448 | TomogramSet::loadTomogram | m.getValueSafely(EMDL_MICROGRAPH_PRE_EXPOSURE, out.cumulativeDose[f], f)
E70 J/tomography/tomogram_set.cpp:473-482 | TomogramSet::loadTomogram | out.frameSequence = IndexSort<double>::sortIndices(out.cumulativeDose) | EMDL_TOMO_IMPORT_FRACT_DOSE | out.cumulativeDose[out.frameSequence[1]] - out.cumulativeDose[out.frameSequence[0]]
E71 src/metadata_table.h:466-472 | MetaDataTable::getValueSafely | if (!getValue(label, value, objectID)) | REPORT_ERROR_STR(
E72 P/_tests/test_project_directory/tilt_series_metadata/tilt_series/220728_TS_01.star:4-35 | - | data_220728_TS_01 | _rlnTomoNominalStageTiltAngle #4 | _rlnTomoNominalTiltAxisAngle #5 | _rlnTomoYTilt #22 | _rlnTomoZRot #23 | _rlnTomoProjX #26 | _rlnTomoProjY #27 | _rlnTomoProjZ #28 | _rlnTomoProjW #29
E73 P/_tests/test_project_directory/tilt_series_metadata/tilt_series/220728_TS_01.star:36-36 | - | 0.001000 | 85.000000 | 9.020000 | 85.267461 | -0.156779229641
E74 P/_tests/test_project_directory/tilt_series_metadata/tilt_series/220728_TS_01.star:37-38 | - | 3.001130 | 12.020000 | -2.99863 | 6.020000
E75 src/metadata_label.h:1362-1366 | - | EMDL_TOMO_NAME, EMDL_STRING, "rlnTomoName" | EMDL_TOMO_TILT_SERIES_NAME, EMDL_STRING, "rlnTomoTiltSeriesName" | EMDL_TOMO_TILT_SERIES_STARFILE, EMDL_STRING, "rlnTomoTiltSeriesStarFile" | "rlnEtomoDirectiveFile"
E76 src/metadata_label.h:1003-1003 | - | EMDL_MICROGRAPH_PRE_EXPOSURE, EMDL_DOUBLE, "rlnMicrographPreExposure" | electrons per square Angstrom
E77 src/metadata_label.h:992-992 | - | EMDL_MICROGRAPH_NAME, EMDL_STRING, "rlnMicrographName"
E78 src/metadata_label.h:1381-1384 | - | EMDL_TOMO_FRAME_COUNT, EMDL_INT, "rlnTomoFrameCount" | EMDL_TOMO_SIZE_X, EMDL_INT, "rlnTomoSizeX" | EMDL_TOMO_SIZE_Y, EMDL_INT, "rlnTomoSizeY" | EMDL_TOMO_SIZE_Z, EMDL_INT, "rlnTomoSizeZ" | bin-1
E79 src/metadata_label.h:1397-1400 | - | EMDL_TOMO_HANDEDNESS, EMDL_DOUBLE, "rlnTomoHand" | EMDL_TOMO_TILT_SERIES_PIXEL_SIZE, EMDL_DOUBLE, "rlnTomoTiltSeriesPixelSize"
E80 src/metadata_label.h:885-889 | - | EMDL_CTF_VOLTAGE, EMDL_DOUBLE, "rlnVoltage" | EMDL_CTF_DEFOCUSU, EMDL_DOUBLE, "rlnDefocusU" | EMDL_CTF_DEFOCUSV, EMDL_DOUBLE, "rlnDefocusV" | EMDL_CTF_DEFOCUS_ANGLE, EMDL_DOUBLE, "rlnDefocusAngle" | EMDL_CTF_CS, EMDL_DOUBLE, "rlnSphericalAberration"
E81 src/metadata_label.h:905-905 | - | EMDL_CTF_Q0, EMDL_DOUBLE, "rlnAmplitudeContrast"
E82 src/metadata_label.h:1386-1395 | - | EMDL_TOMO_XTILT, EMDL_DOUBLE, "rlnTomoXTilt" | EMDL_TOMO_YTILT, EMDL_DOUBLE, "rlnTomoYTilt" | EMDL_TOMO_ZROT, EMDL_DOUBLE, "rlnTomoZRot" | EMDL_TOMO_XSHIFT_ANGST, EMDL_DOUBLE, "rlnTomoXShiftAngst" | EMDL_TOMO_YSHIFT_ANGST, EMDL_DOUBLE, "rlnTomoYShiftAngst" | "rlnTomoProjX" | "rlnTomoProjY" | "rlnTomoProjZ" | "rlnTomoProjW"
E83 src/metadata_label.h:1446-1449 | - | EMDL_TOMO_DEFORMATION_GRID_SIZE_X | rlnTomoDeformationGridSizeX | EMDL_TOMO_DEFORMATION_GRID_SIZE_Y | rlnTomoDeformationGridSizeY | EMDL_TOMO_DEFORMATION_TYPE | EMDL_TOMO_DEFORMATION_COEFFICIENTS
E112 src/metadata_table.cpp:1340-1356 | MetaDataTable::read | FileName fn_read = filename.removeFileFormat() | std::ifstream in(fn_read.data(), std::ios_base::in) | if (in.fail()) | readStar(in, name, do_only_count)
E113 src/filename.cpp:337-345 | FileName::removeFileFormat | size_t found=rfind(":") | if (found!=std::string::npos) | return substr(0, found)
E114 src/filename.cpp:321-334 | FileName::getFileFormat | find("#") | return "raw" | rfind(":") | rfind(".") | return result.toLowercase()
E115 src/filename.cpp:95-120 | FileName::decompose | size_t idx = find('@') | (*this)[i] < '0' | no = textToInteger(substr(0, idx)) | str = substr(idx + 1,length() - idx) | no = -1
E116 src/image.h:231-268 | - | void openFile(const FileName &name | ext_name = name.getFileFormat() | name.decompose(dump, fileName) | fileName = fileName.removeFileFormat() | fileName.find_first_of("%") | fileName = fileName.substr(0, found)
E117 src/image.h:528-540 | - | int read(const FileName &name, bool readdata=true, long int select_img=-1, bool mapData = false, bool is_2D = false) | hFile.openFile(name) | _read(name, hFile, readdata, select_img, mapData, is_2D)
E118 src/image.h:1397-1420 | - | int _read(const FileName &name | name.decompose(dump, filename) | if (dump > 0) | dump-- | select_img = dump
E119 src/image.h:1442-1450 | - | ext_name.contains("mrcs") | readMRC(select_img, true, name) | select_img >= 0 && ext_name.contains("mrc") | readMRC(select_img, false, name)
E120 src/rwMRC.h:252-269 | - | int readMRC(long int img_select | fread(header, MRCSIZE, 1, fimg) | parseMRCHeader(header, img_select, isStack, name)
E121 src/rwMRC.h:143-165 | - | DataType parseMRCHeader(MRChead *header | _xDim = (int) header->nx | _yDim = (int) header->ny | _zDim = (int) header->nz
E122 src/rwMRC.h:198-213 | - | switch (header->mode) | case 2: | datatype = Float | case 3: | case 4: | REPORT_ERROR("readMRC: only real-space images may be read into RELION.")
E123 src/image.h:202-209 | - | class fImageHandler | FileName  ext_name
E124 src/image.h:402-499 | - | class Image | #include "src/rwMRC.h"
E125 J/tomography/tomogram_set.cpp:409-417 | TomogramSet::loadTomogram | CTF& ctf = out.centralCTFs[f] | ctf.Q0 = out.optics.Q0 | ctf.Cs = out.optics.Cs | ctf.kV = out.optics.voltage
E126 J/tomography/tomogram_set.cpp:446-448 | TomogramSet::loadTomogram | ctf.initialise()
E127 src/ctf.cpp:211-245 | CTF::initialise | RFLOAT local_Cs = Cs * 1e7 | RFLOAT local_kV = kV * 1e3 | lambda=12.2643247 / sqrt(local_kV | if (Q0 < 0. || Q0 > 1.) | if (ABS(DeltafU) < 1e-6 && ABS(DeltafV) < 1e-6 && ABS(Q0) < 1e-6 && ABS(Cs) < 1e-6) | REPORT_ERROR("CTF::initialise:
E128 src/macros.h:130-130 | - | #define ABS(x) (((x) >= 0) ? (x) : (-(x)))
E129 src/metadata_table.cpp:1218-1251 | MetaDataTable::readStar | RELION does not support CR+LF | line.find("data_") | name == token | line.find("loop_") | return readStarLoop(in, do_only_count)
E130 src/metadata_table.cpp:1036-1076 | MetaDataTable::readStarLoop | line = simplify(line) | line[0] == '#' | line[0] == ';' | if (line[0] == '_') | addLabel(label, token) | found first data line
E131 src/metadata_table.cpp:1081-1125 | MetaDataTable::readStarLoop | num_labels = activeLabels.size() | while (nextTokenInSTAR(line, pos, value)) | labelPosition >= num_labels | labelPosition < num_labels && num_labels > 2 | contains fewer columns
E132 CMakeLists.txt:140-140 | - | option(DoublePrec_CPU "DoublePrec_CPU" ON)
E133 CMakeLists.txt:162-167 | - | if(DoublePrec_CPU) | Setting cpu precision to double | Setting cpu precision to single | add_definitions(-DRELION_SINGLE_PRECISION)
E134 src/ctf.h:56-61 | - | class CTF | RFLOAT K1
E135 src/ctf.h:87-105 | - | RFLOAT kV | RFLOAT DeltafU | RFLOAT DeltafV | RFLOAT azimuthal_angle | RFLOAT Cs
E136 src/ctf.h:126-127 | - | RFLOAT Q0
E137 J/optics/optics_data.h:6-14 | - | class OpticsData | double voltage, pixelSize, Cs, Q0
```

</details>

## Geometry

**Source interpretation (E57–E65, E67, E79, E82, E85–E99, E107–E111)**. `Tomogram::setProjectionMatrix` converts the stored values to a **forward specimen-to-image** map. It transforms a homogeneous column point with `w=1`. Let `v=(x,y,z)` be a point in bin-1 tomogram pixels, `C=(W/2,H/2,D/2)` with real division for the specimen dimensions and `c=(floor(nx/2),floor(ny/2))` for the positive image dimensions in X,Y order. Let `sx,sy` be the two stored Å shifts. For the undeformed case,

```text
q = c + (sx/p, sy/p) + XY[ Rz(Z) Ry(Y) Rx(X) (v − C) ]
```

- Rotations use degrees converted by `π/180`, right-handed about fixed X, Y, then Z. The numeric directions are unambiguous without a screen convention. For these writers `X=0`. Given `(a,b,d)=v−C`, let `u=a cos Y+d sin Y`. The rotated XY is `(u cos Z−b sin Z, u sin Z+b cos Z)`. Positive Y takes +X toward −Z. Positive Z takes +X toward +Y. Add the camera-plane shifts **after** rotation. This does not specify an inverse image warp.
- Use finite `p≥0.001` Å/pixel. The reader rejects values below that threshold, including the missing-value sentinel. It divides the shifts by the same pixel size that the writer multiplied by. There is no extra binning, one-based correction, hand-dependent reflection or implicit horizontal or vertical flip in this matrix.
- **Contradiction resolved**. The Python helper `tilt_series_alignment_parameters_to_relion_projection_matrices` mentions YZX and uses real halves for both centers. It has no caller on these routes. The actual reader uses the axis-angle overload, composes `s1 s2 Rz Ry Rx s0` and truncates only the image half sizes. The two final translations commute. The example below tests the C++ path.

**Asymmetric check**. Reuse the first tilt's `(0,−25°,37°,8.75 Å,−3.125 Å)` and `p=2.5` in a separate geometry fixture. With `(W,H,D)=(81,63,45)`, `(nx,ny)=(101,79)` and `v=(44.5,28.5,28.5)` we obtain `v−C=(4,−3,6)`, `u=1.08952158`, `c=(50,39)` and a pixel translation `(+3.5,−1.25)`. Both the scalar formula and the compiled method yield **`q=(56.17557569,36.00978392)`**. Using real image halves instead would add 0.5 to each component. Changing the sign, pixel scale or rotation order also changes the result.

<details>
<summary>Fractional dose label and projection evidence · E84–E99, E107–E111</summary>

```evidence
E84 src/metadata_label.h:1436-1436 | - | EMDL_TOMO_IMPORT_FRACT_DOSE, EMDL_DOUBLE, "rlnTomoImportFractionalDose"
E85 J/tomography/tomogram.cpp:17-36 | Tomogram::setProjectionMatrix | void Tomogram::setProjectionMatrix(int f, RFLOAT xtilt, RFLOAT ytilt, RFLOAT zrot, RFLOAT xshift_angst, RFLOAT yshift_angst) | transformations = s2 @ s1 @ r2 @ r1 @ r0 @ s0
E86 J/tomography/tomogram.cpp:38-54 | Tomogram::setProjectionMatrix | optics.pixelSize < 0.001 | specimen_center(centre.x, centre.y, centre.z) | s0.translation(-specimen_center) | xshift_angst / optics.pixelSize, yshift_angst / optics.pixelSize | s1.translation(specimen_shifts) | stack.getSizeVector() | int(tilt_image_center_int[0]/2) | int(tilt_image_center_int[1]/2) | s2.translation(tilt_image_center)
E87 J/tomography/tomogram.cpp:56-64 | Tomogram::setProjectionMatrix | r0.rotation(xaxis, xtilt) | r1.rotation(yaxis, ytilt) | r2.rotation(zaxis, zrot) | projectionMatrices[f] = s1 * s2 * r2 * r1 * r0 * s0
E88 J/tomography/tomogram.h:15-29 | - | class Tomogram | BufferedImage<float> stack | std::vector<gravis::d4Matrix> projectionMatrices
E89 J/image/buffered_image.h:7-8 | - | class BufferedImage : public RawImage<T>
E90 J/image/raw_image.h:441-448 | RawImage<T>::getSizeVector | out[0] = xdim | out[1] = ydim | out[2] = zdim
E91 J/gravis/t4Matrix.h:565-571 | - | t4Matrix<T>::rotation(const t3Vector<T>& axis, T angle) | out.copy(t3Matrix<T>::rotation(axis, angle))
E92 J/gravis/t3Matrix.h:476-496 | - | t3Matrix<T>::rotation(const t3Vector<T>& axis, T angle) | angle *= (PI / 180.0) | s(0, -n.z, n.y, | n.z, 0, -n.x, | -n.y, n.x, 0) | return nnt + T(cos(angle))*(t3Matrix() - nnt) + T(sin(angle))*s
E93 J/gravis/t4Matrix.h:524-541 | - | t4Matrix<T>::copy(const t3Matrix<T>& mat) | m[4 * j + i] = mat.m[3 * j + i] | t4Matrix<T>::translation(const t3Vector<T>& t) | T(1), T(0), T(0), t.x | T(0), T(1), T(0), t.y
E94 J/gravis/t4Matrix.h:291-327 | - | t4Matrix<T>::operator*(const t4Vector<T>& op) | m[12]*op.w | m[13]*op.w | t4Matrix<T>::operator* (const t4Matrix<T>& op) | m[0]*op.m[ 0] + m[4]*op.m[ 1]
E95 J/gravis/t4Vector.h:35-35 | - | explicit t4Vector (const t3Vector<T>& vec) | w(1.0)
E96 J/gravis/t4Vector.h:132-135 | - | xy() const | return t2Vector<T>(x, y)
E97 A/_job_utils.py:25-52 | tilt_series_alignment_parameters_to_relion_projection_matrices | YZX intrinsic Euler angles
E98 A/_job_utils.py:53-66 | tilt_series_alignment_parameters_to_relion_projection_matrices | tilt_image_center = tilt_image_dimensions / 2 | specimen_center = tomogram_dimensions / 2 | transformations = s2 @ s1 @ r2 @ r1 @ r0 @ s0
E99 J/gravis/t4Matrix.h:631-632 | - | typedef t4Matrix<double> d4Matrix
E107 J/gravis/t2Vector.h:21-30 | - | class t2Vector | t2Vector(T _x, T _y) : x(_x), y(_y)
E108 J/gravis/t3Vector.h:523-523 | - | typedef t3Vector<double> d3Vector
E109 J/gravis/t4Vector.h:347-347 | - | typedef t4Vector<double> d4Vector
E110 src/macros.h:71-77 | - | #ifdef RELION_SINGLE_PRECISION | #define RFLOAT float | #define RFLOAT double
E111 src/macros.h:104-104 | - | #define PI 3.14159265358979323846
```

</details>

## Checks

Run from the directory containing this report. The first command needs Python 3.11+ and Git. The second runs the same checks plus the synthetic experiment in either test environment below. It also works on Python 3.10 with pip's bundled TOML reader. Use `-B` to avoid writing bytecode upstream.

```sh
python3 -B check_relion_alignment.py
python -B check_relion_alignment.py --probe
```

- **Mechanical result** — 137 references in 42 files, 553 literal anchors, 32 distinct STAR labels and one parsed registration. **0 invalid, 0 unchecked**. The checker compares file bytes with the pinned Git blobs, checks bounds, Python AST scopes including decorators, qualified C++ definition spans or direct signature text, evidence IDs and call-site literals. Git searches find only the definitions of the projection and abort helpers within the Python package. The probe checks the three Typer commands, actual flag spellings and required sets. These checks establish presence and scope. The branch and conversion analysis above supplies the interpretation.
- **CLI result** — Both environments passed. The checker loads the registered callable from the pin and uses Typer's test runner in a temporary project with real MRC and STAR I/O. It replaces both external alignment modules and their parsers with controlled responses. It checks argument values, sorted asymmetric pixels, outputs, log files, markers, single-name failures, stale files, partial and empty results, missing MRC and length mismatch. It also reproduces both IMOD broadcasts, singleton-row and integer-array failures, IMOD label reindexing, integer scaling with a float64 control, reserved STAR tokens, a colon in an output path, and Python reading MRC mode 4. A seeded Y of 99 was overwritten by −25 while all four legacy projection columns survived. Fixtures intentionally omit unrelated optics and use unequal nominal axes to isolate callback behavior. They are not full tomograms.
- **Environments** — Both used pandas 2.3.3, starfile 0.5.13, makefun 1.16.0 and einops 0.8.2. The first used Python 3.10.22, NumPy 1.26.1, Pydantic 1.10.18, Typer 0.9.0, Click 8.1.8, mrcfile 1.4.3, Rich 15.0.0 and PyArrow 22.0.0. The second used Python 3.13.9, NumPy 2.4.6, Pydantic 2.12.4, Typer 0.17.4, Click 8.2.1, mrcfile 1.5.4, Rich 14.2.0 and PyArrow 21.0.0. The omitted-GPU and integer-overflow assertions are specific to these tested Typer and NumPy versions.
- **Projection result** — The C++17 probe below compiles the pinned method verbatim with its real matrix headers, a minimal state fixture and a local error hook. It checks the asymmetric point numerically. It also exercises the reader's filename method, mode 2–4 cases and CTF rejection clauses in isolation. It tests the last-colon truncation, a valid CTF, both invalid contrast bounds, the all-small condition and its strict threshold with both CPU precisions. The harness does not build a full RELION application or perform a full C++ STAR read.

<details>
<summary>Reproduce the projection and reader checks from the workspace root</summary>

```sh
(
set -eu
cd external_source/relion
D=$(mktemp -d)
{
cat <<'CPP'
#include <vector>
#include "src/jaz/gravis/t2Vector.h"
#include "src/jaz/gravis/t4Matrix.h"
#undef REPORT_ERROR
#define REPORT_ERROR(msg) throw msg
using namespace gravis;
struct Tomogram {
  struct { double pixelSize = 2.5; } optics;
  struct { std::vector<long> getSizeVector() {return {101,79,3};} } stack;
  d3Vector centre{40.5,31.5,22.5};
  d4Matrix projectionMatrices[1];
  void setProjectionMatrix(int,RFLOAT,RFLOAT,RFLOAT,RFLOAT,RFLOAT);
};
CPP
sed -n '17,64p' src/jaz/tomography/tomogram.cpp
cat <<'CPP'
struct FileName : std::string {
  using std::string::string;
  FileName(const std::string& s) : std::string(s) {}
  FileName removeFileFormat() const;
};
CPP
sed -n '337,345p' src/filename.cpp
cat <<'CPP'
bool acceptsMode(int mode) {
  enum { Other, Float } datatype = Other;
  try {
    switch (mode) {
CPP
sed -n '206,212p' src/rwMRC.h
cat <<'CPP'
    }
  } catch (const char*) { return false; }
  return datatype == Float;
}
bool passesGuards(RFLOAT DeltafU, RFLOAT DeltafV, RFLOAT Q0, RFLOAT Cs) {
  try {
CPP
sed -n '241,245p' src/ctf.cpp
cat <<'CPP'
  } catch (const char*) { return false; }
  return true;
}
int main() {
  if (FileName("IMOD:patch/tilt_series/001.star").removeFileFormat() != "IMOD") return 2;
  if (!acceptsMode(2) || acceptsMode(3) || acceptsMode(4)) return 3;
  if (!passesGuards(12000,14000,.1,2.7) || passesGuards(12000,14000,1.1,2.7)
      || passesGuards(12000,14000,-.1,2.7) || passesGuards(-.9e-6,0,0,0)
      || !passesGuards(-1.1e-6,0,0,0)) return 4;
  bool boundary = passesGuards(-1e-6,0,0,0);
  std::cout << 8*sizeof(RFLOAT) << "-bit threshold passes " << boundary << "\n";
  if (boundary != (sizeof(RFLOAT) == sizeof(double))) return 5;
  Tomogram t;
  t.setProjectionMatrix(0,0,-25,37,8.75,-3.125);
  auto q = t.projectionMatrices[0]*d4Vector(d3Vector(44.5,28.5,28.5));
  std::cout << std::setprecision(12) << q.x << " " << q.y << "\n";
  return !(std::abs(q.x-56.1755756904)<1e-8 && std::abs(q.y-36.0097839234)<1e-8);
}
CPP
} > "$D/probe.cpp"
c++ -std=c++17 -I. "$D/probe.cpp" -o "$D/point"
"$D/point"
c++ -std=c++17 -I. -DRELION_SINGLE_PRECISION "$D/probe.cpp" -o "$D/point32"
"$D/point32"
)
```

</details>

**Remaining limits**. No unresolved conversion or dispatch choice within the pinned RELION interface. Backend binary compatibility, native flags, raw file conventions and any dependency's actual handling of skipped, excluded or reordered views were not tested. A deployment must establish that its installed providers satisfy the stated ordering, shape and numeric requirements. Reject unsupported versions or unverified associations. This report makes no claim about native alignment quality.

## Independent verification

**Attempt 1 — FAIL.** The independent verifier reran 111 source references, both CLI probes and the C++ point test. The review found silent IMOD broadcasting and an offset dtype constraint, incompatible paths and MRC modes at the first reader, and missing CTF validity checks. The revised [exchange](#backend-exchange), [failure cases](#completion), [reader requirements](#first-reader) and summary address these findings. The expanded checks passed. One failure recorded on the first submission.

**Attempt 2 — FAIL.** The second fresh verifier reproduced 128 source references, both Python probes and the compiled checks. Four new findings concern integer overflow when scaling shifts on all routes, IMOD DataFrame index alignment, unsafe first-field STAR tokens, and precision at the CTF threshold. The revised [provider checks](#backend-exchange), [STAR and precision checks](#first-reader), summary and [experiments](#checks) address all four. Two failed attempts.

**Attempt 3 — PASS.** A fresh independent verifier confirmed A–G and the applicable H checks, including all six summary rows for AreTomo, IMOD fiducials and IMOD patch tracking. They reproduced all 137 references with zero invalid or unchecked, both CLI suites, both CPU precision checks and the projection point. They confirmed the handling of partial and stale outputs, broadcast, reindexing, overflow and first-reader constraints. No outstanding in-scope findings or blockers. R1 stopped on this verdict.

## WedgeTomo implementation summary

| Action | Required implementation details |
|---|---|
| Execute | From the project root run `relion_tomo_align_tilt_series MODE --tilt-series-star-file S --output-directory O --pipeline_control O` plus the mode arguments below. Use a fresh `O` with plain paths throughout (no `: @ # %`). The optional pipeline parameter enables markers there and defaults to absent. Omit `--tomogram-name`, even for a one-row set. RELION reads the set, loops serially, sorts each series, calls `lil_aretomo` or `yet_another_imod_wrapper`, writes series STARs then the batch STAR and logs. [Exact commands](#invocation) |
| Supply | Install the pinned package with **both** wrapper APIs and the selected native environment. Check [dependency versions](#invocation). Use STAR-safe string tokens throughout. Start IDs and path components with a letter or digit, avoid reserved prefixes such as `data_`, and stage reversible aliases if needed. `S` is `data_global` with unique string `rlnTomoName=T`, `rlnTomoTiltSeriesStarFile` and `rlnTomoTiltSeriesPixelSize=p` in Å/px. Each `data_T` has `rlnMicrographName` pointing to individual same-size real 2D `.mrc` images (prefer float32 mode 2), `rlnTomoNominalStageTiltAngle` and constant `rlnTomoNominalTiltAxisAngle` in degrees. Retain `rlnMicrographPreExposure` and [size, optics, hand and CTF fields](#first-reader). **AreTomo** accepts `--sample-thickness-nanometers 150` by default, `--do-tilt-angle-offset-correction` off by default and repeated zero-based `--gpu N` (omitted gives `[]` on Typer 0.9.0, `None` on 0.17.4). **IMOD:fiducials** requires `--nominal-fiducial-diameter-nanometers D`. **IMOD:patch-tracking** requires `--patch-size-nanometers L --patch-overlap-percentage P`. [Inputs](#input-and-order) |
| Convert | Supply original nm, percent and degrees. RELION sorts by increasing nominal stage angle, takes the axis at original index 0 and passes fiducial `D` unchanged or patch `int(10 × L)` with unchanged `P`. It writes XYZ degrees and XY Å. Verify both providers yield positional `(N,2)` unlabeled NumPy shifts in float64 or equivalent safe arithmetic before scaling. A labeled IMOD DataFrame can misassign shifts and integers can overflow. **AreTomo** gives `(0,TILT,ROT)` and `p(TX,TY)`. **IMOD** gives `(0,TLT−offset,XF rotation initialized from the log axis)` with absent offset treated as zero, and `p × parsed specimen shifts` from a separate XF read. Require writable floating TLT data for in-place offset correction. Never repeat these conversions. The [forward map](#geometry) centers the specimen, rotates X then Y then Z, adds integer image half sizes and shifts divided by `p`. [Exchange](#backend-exchange) |
| Retrieve | Read `O/aligned_tilt_series.star`, follow each `T` to `O/tilt_series/T.star` and read `rlnTomoXTilt`, `rlnTomoYTilt`, `rlnTomoZRot`, `rlnTomoXShiftAngst`, `rlnTomoYShiftAngst`. Match sorted position to the saved permutation and image identity. `O/external/T/` holds dependency artifacts. Resolve pointers from the project root, never using the IMOD mode's colon in a path. Verify any `rlnEtomoDirectiveFile` pointer separately. [Outputs](#completion) |
| Validate | Round-trip both STAR levels. Verify IDs, paths, finite values, `p≥0.001`, common grid, unambiguous angles and per-image scaled shifts. Require [valid CTF](#first-reader) with positive kV, contrast in `[0,1]` and at least one of defocus U/V, contrast or Cs of magnitude `≥1e−6` after the CPU precision cast (check both if unknown). Reject legacy matrices, conflicting stacks or deformations. Require ordered, full provider data before assignment. For `N` tilts verify `N` AreTomo rows or IMOD TLT and Z shapes `(N,)`. Reject unverified arrays even with full STARs because IMOD partial data can broadcast. Require exit zero, fresh `RELION_JOB_EXIT_SUCCESS` alone with pipeline control and the exact requested series and tilt sets with five finite values each and X zero. Reject `RELION_JOB_EXIT_FAILURE` or missing, partial, stale or misordered output. Fiducials skips existing STARs. All request reuse and can swallow `RuntimeError`. [Failure handling](#completion) |
| Preserve | Keep original STARs, images, IDs, alias maps, exclusions, acquisition indices, exposures, sorted-to-original mapping, coordinate and optics metadata, result files and backend directories. Record working directory, command, revision, environment, versions, stdout, stderr, logs and markers. Retry separately without destroying evidence. [Association](#input-and-order) |
