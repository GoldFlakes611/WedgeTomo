# WedgeTomo — Stage 2 Development Plan
## Scientist-facing CLI, metadata interoperability and processing pipelines

**Review scope.** Before assigning, conducting or resuming a review, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Apply its release-blocking criteria and five-review stop to every milestone. Historical examples and evidence do not expand the assignment.

**Status:** CPU-only Phase A complete · A0–A7 passed · 18 December 2026 at 09:18 UTC
**Baseline:** WedgeTomo 0.1.0, accepted Stage 1 release
**Development environment:** macOS initially, followed by Ubuntu on WSL with NVIDIA GPU support
**Authorization:** The user invoked the Stage 2 overnight prompt for CPU-only Phase A, A0–A7, at 04:46:30 UTC on 18 December 2026. The 12:46:30 UTC target reserved the last hour from 11:46:30 UTC. Verification finished early. See [project summary](../../../SUMMARY.md#release-status) for scope. Phases B–D remain deferred.

[Stage 2 deliverables](STAGE_2_DELIVERABLES.md) · [Phase A overnight prompt](STAGE_2_OVERNIGHT_PROMPT.md)

---

## 1. Vision

WedgeTomo should provide scientists with a unified, reproducible cryo-electron tomography processing environment in which they can select the computational software best suited to each individual processing step.

A scientist should be able to perform motion correction using Warp, estimate CTF using AreTomo, align tilt series using IMOD, reconstruct tomograms using RELION and perform template matching using PyTom, wherever scientific compatibility permits.

WedgeTomo should handle the underlying metadata conversions, file organization, execution, validation and provenance automatically.

The scientist should be concerned primarily with:

- What operation they want to perform.
- Which data they want to process.
- Which computational backend they want to use.
- Which scientific parameters they want to specify.
- How to evaluate and use the resulting data.

The architecture should support future development through subtomogram averaging, classification and refinement without requiring a fundamental redesign of the metadata system.

## 2. Core design principles

| Principle | Requirement |
|---|---|
| Scientific independence | WedgeTomo owns its internal scientific metadata model. |
| Backend independence | Computational packages are accessed through dedicated adapters. |
| Interoperability | Compatible processing results can be exchanged between software packages. |
| Transparency | Native scientific outputs, parameters and execution records remain accessible. |
| Reproducibility | Every processing attempt records its exact inputs, parameters, software and outputs. |
| Accessibility | Scientists can run jobs through straightforward terminal commands. |
| Flexibility | Users can enter the pipeline at any supported processing stage. |
| Scientific integrity | Unsupported conversions and ambiguous metadata must be identified explicitly. |
| Portability | Projects can be transferred between machines without losing their scientific history. |
| Extensibility | Additional backends and job types can be introduced through the existing architecture. |

---

# Part I — User experience

## 3. Command-line interface

The primary command structure should be:

```bash
wedge job <operation> \
    --input <input> \
    --output <output> \
    --backend <backend> \
    [parameters]
```

For example:

```bash
wedge job align \
    --input ExcludeTiltImages/job004 \
    --output AlignTiltSeries/job005 \
    --backend imod \
    --method fiducial \
    --fiducial-diameter 10 \
    --bin 4
```

The CLI should support:

- Folder-based input and output references.
- Job-number shorthand.
- Automatic output directory generation.
- Explicit output directory specification.
- Backend-specific scientific parameters.
- Multiple input dependencies.
- Human-readable terminal output.
- Machine-readable output for scripting.
- Parameter validation before execution.
- Execution previews.
- Reuse of previous job configurations.

The existing JSON configuration functionality should remain available for advanced users, automation and reproducibility.

All example commands in this document describe proposed behavior. Exact flags will depend on backend investigation.

### 3.1 Folder-based job connections

Folder-based connections are the preferred interface.

```bash
wedge job align --input ExcludeTiltImages/job004 --backend imod
```

Job numbers should provide an equivalent shorthand.

```bash
wedge job align --input 4 --backend imod
```

In both cases, WedgeTomo resolves the input to a specific immutable scientific revision.

### 3.2 Parameter exposure

Scientists should have access to all supported scientific parameters of the selected backend.

```bash
wedge job align --help
```

Displays general alignment options and available backends.

```bash
wedge job align --backend imod --help
```

Displays IMOD-specific parameters, descriptions, units, defaults, constraints and available methods.

The system should distinguish between:

- Common scientific parameters.
- Backend-specific parameters.
- Parameters inherited from upstream metadata.
- Computational resource settings.
- Parameters calculated automatically by WedgeTomo.

Inherited metadata should remain inspectable. Explicit overrides should be validated and recorded.

### 3.3 Execution previews

Before executing a computationally expensive operation, scientists should be able to inspect the proposed job.

```bash
wedge job reconstruct \
    --input AlignTiltSeries/job005 \
    --backend relion \
    --angpix 10 \
    --dry-run
```

An illustrative preview:

```text
WedgeTomo — Tomogram Reconstruction

Backend            RELION
Input              AlignTiltSeries/job005
Output             ReconstructTomograms/job006

Tilt series        24
Included images    982
Excluded images    26
Input sampling     2.70 Å/px
Output sampling    10.00 Å/px

Alignment          IMOD global alignment
CTF estimation     Available
Dose metadata      Available

Compatibility      Verified

No processing performed.
```

## 4. Project organization

WedgeTomo should adopt a RELION-style filesystem organization with globally sequential job numbers.

```text
MyProject/
├── .wedge/
├── Movies/
├── Metadata/
├── Import/
│   └── job001/
├── MotionCorr/
│   └── job002/
├── CtfFind/
│   └── job003/
├── ExcludeTiltImages/
│   └── job004/
├── AlignTiltSeries/
│   ├── job005/
│   └── job006/
├── CheckHandedness/
│   └── job007/
├── ReconstructTomograms/
│   ├── job008/
│   └── job009/
├── PickParticles/
│   └── job010/
└── Import/
    └── job011/
```

Here, `job011` would reside alongside `job001` within the same `Import/` directory and could represent a subsequently imported mask, reference or external result.

The project database remains responsible for scientific relationships and provenance. The filesystem provides a familiar, browsable representation of the project.

### 4.1 Job directories

An alignment job might contain:

```text
AlignTiltSeries/job005/
├── job.json
├── run.sh
├── run.out
├── run.err
├── metadata/
├── TS_001/
│   ├── TS_001.xf
│   ├── TS_001.tlt
│   └── TS_001.fid
├── TS_002/
│   └── ...
└── reports/
```

The final contents will depend on the backend and operation.

Native outputs should remain usable with external scientific software wherever possible. Wedge should preserve the native files and independently record their scientific interpretation.

Manual modifications should be incorporated through an explicit import or revision operation, protecting previously consumed results.

### 4.2 Job management

Existing job-management capabilities should be retained and made more approachable.

```bash
wedge job list
wedge job status 5
wedge job info AlignTiltSeries/job005
wedge job logs 5
wedge job cancel 5
wedge job retry 5
wedge job clone 5
```

An illustrative job listing:

```text
 ID    Operation             Backend      Input     Status
 ───────────────────────────────────────────────────────────
 001   Import                SerialEM     —         Complete
 002   Motion correction     Warp         001       Complete
 003   CTF estimation        AreTomo      002       Complete
 004   Exclude tilt images   Wedge        003       Complete
 005   Alignment             IMOD         004       Complete
 006   Alignment             AreTomo      004       Complete
 007   Reconstruction        RELION       005       Running
 008   Reconstruction        IMOD         006       Pending
```

---

# Part II — Scientific processing pipeline

## 5. Processing operations

The following operations define the initial target workflow.

| Operation | Proposed command | Directory |
|---|---|---|
| Import | `wedge job import` | `Import/` |
| Motion correction | `wedge job motion` | `MotionCorr/` |
| CTF estimation | `wedge job ctf` | `CtfFind/` |
| Exclusion | `wedge job exclude` | `ExcludeTiltImages/` |
| Tilt-series alignment | `wedge job align` | `AlignTiltSeries/` |
| Handedness assessment | `wedge job hand` | `CheckHandedness/` |
| Tomogram reconstruction | `wedge job reconstruct` | `ReconstructTomograms/` |
| Particle picking | `wedge job pick` | `PickParticles/` |

Future operations should include filtering, denoising, mask creation, extraction, subtomogram averaging, classification, refinement and related processing.

### 5.1 Example end-to-end workflow

```bash
wedge job import \
    --input "Movies/*.tif" \
    --mdoc "Metadata/*.mdoc" \
    --angpix 1.35 \
    --voltage 300 \
    --cs 2.7
```

```bash
wedge job motion \
    --input Import/job001 \
    --backend warp
```

```bash
wedge job ctf \
    --input MotionCorr/job002 \
    --backend aretomo
```

```bash
wedge job exclude \
    --input CtfFind/job003 \
    --max-tilt 60
```

```bash
wedge job align \
    --input ExcludeTiltImages/job004 \
    --backend imod \
    --method fiducial \
    --fiducial-diameter 10
```

```bash
wedge job hand \
    --input AlignTiltSeries/job005 \
    --method defocus
```

```bash
wedge job reconstruct \
    --input CheckHandedness/job006 \
    --backend relion \
    --angpix 10
```

```bash
wedge job pick \
    --input ReconstructTomograms/job007 \
    --backend pytom \
    --template Import/job008 \
    --mask Import/job009
```

This is a target interoperability scenario whose feasibility must be investigated.

### 5.2 Nonlinear workflows

WedgeTomo should support branching, alternative processing strategies and repeated operations.

```text
                   Import
                      │
               Motion correction
                      │
                CTF estimation
                      │
                  Exclusion
                      │
             ┌────────┴────────┐
             │                 │
        IMOD alignment    AreTomo alignment
             │                 │
       ┌─────┴─────┐           │
       │           │           │
     IMOD       RELION       Warp
    Recon        Recon       Recon
       │           │           │
       └───────────┴───────────┘
                   │
                Evaluation
```

The pipeline should also accommodate:

- Re-estimation of CTF following alignment.
- Alternative exclusion selections.
- Reprocessing individual tilt series.
- Reconstruction at multiple pixel sizes.
- Multiple picking strategies.
- Combining independently generated scientific assets.

Job eligibility should be determined by available scientific inputs and backend requirements.

### 5.3 Handedness

The design must distinguish between:

- Defocus handedness.
- Geometric coordinate handedness.
- Physical or biological handedness.

These represent different scientific questions and may require different evidence.

For example, Warp separates defocus handedness assessment from physical handedness assessment using template matching against mirrored references.

The system should record what was measured, the method used, the evidence obtained and any correction applied.

Reference: [WarpTools tilt-series tutorial](https://warpem.github.io/user_guide/warptools/quick_start_warptools_tilt_series/).

---

# Part III — Independent scientific metadata

## 6. WedgeTomo metadata model

This is the central architectural requirement of Stage 2.

WedgeTomo must maintain an independent, consistent scientific representation of the processing pipeline.

```text
 Warp    AreTomo    IMOD    RELION    PyTom    Other
   ↕        ↕        ↕        ↕        ↕        ↕
 ┌──────────────────────────────────────────────────┐
 │           Backend-specific adapters              │
 └──────────────────────────────────────────────────┘
                         ↕
 ┌──────────────────────────────────────────────────┐
 │             Wedge scientific model               │
 │                                                  │
 │ Acquisition     Images          Tilt series      │
 │ Motion          Dose            CTF              │
 │ Geometry        Alignments      Exclusions       │
 │ Tomograms       Particles       References       │
 │ Masks           Refinements     Provenance       │
 └──────────────────────────────────────────────────┘
```

External software formats are supported representations of Wedge scientific records. No external package defines WedgeTomo's internal metadata conventions.

The existing project-local database and immutable revision architecture should be extended wherever appropriate.

### 6.1 Scientific entities

The metadata model should accommodate the following entities.

| Entity | Example information |
|---|---|
| Acquisition | Microscope, voltage, Cs, detector, optics group |
| Dataset | Collections of tilt series and their relationships |
| Tilt series | Series identity, acquisition order, tilt axis |
| Tilt image | Stable identity, nominal angle, dose, acquisition time |
| Movie | Frames, sampling, gain reference, exposure |
| Motion correction | Frame shifts, local motion, corrected images |
| CTF | Defocus, astigmatism, phase shift, fit quality |
| Selection | Included and excluded series or images |
| Alignment | Global transformations, local deformations, geometry |
| Reconstruction | Volume dimensions, sampling, orientation, corrections |
| Particle | Coordinates, orientations, scores, parent tomogram |
| Reference | Density map, sampling, origin, symmetry |
| Mask | Spatial definition, parent reference, sampling |
| Refinement | Updated poses, geometry, trajectories, CTF |
| Provenance | Software versions, parameters, source files, conversions |

The precise schema should follow scientific investigation.

### 6.2 Metadata propagation

When a scientist connects an upstream job, Wedge should automatically recover all applicable metadata.

For example, a reconstruction job should be able to inherit:

- Microscope parameters.
- Pixel sizes and binning history.
- Tilt angles and acquisition order.
- Accumulated dose.
- Motion correction history.
- CTF parameters.
- Excluded views.
- Alignment transformations.
- Coordinate conventions.
- Relevant handedness decisions.

An important requirement is distinguishing original measurements, derived values, user-supplied overrides and assumptions.

### 6.3 Multiple scientific inputs

The current single-parent model will need to accommodate jobs with multiple independently versioned inputs.

For example:

```bash
wedge job pick \
    --input ReconstructTomograms/job010 \
    --template Import/job011 \
    --mask Import/job012 \
    --backend pytom
```

All three inputs must be recorded independently.

This will become increasingly important during subtomogram averaging, where a single operation may depend on particles, tomograms, references, masks, half-maps and previous refinement results.

### 6.4 Coordinate systems and correction history

The scientific model must explicitly represent:

- Physical units.
- Pixel and voxel dimensions.
- Coordinate origins.
- Axis directions and ordering.
- Coordinate handedness.
- Rotation conventions.
- Binning and cropping.
- Image and volume transformations.
- Original and effective tilt angles.
- Global and local alignment models.
- Applied and unapplied corrections.

Wedge must prevent accidental double application of motion correction, dose weighting, alignment, CTF correction or other transformations.

---

# Part IV — Universal import system

## 7. Import as a scientific operation

The import job should become a comprehensive mechanism for introducing external scientific data into WedgeTomo at any supported processing stage.

**Import is particularly important for users who have already invested substantial computational time in another software package.**

They should be able to continue their work in Wedge without unnecessarily repeating earlier processing.

### 7.1 Supported import categories

| Category | Potential inputs |
|---|---|
| Raw acquisition | Movies, MDOC files, gain references |
| Corrected images | Motion-corrected images and associated metadata |
| Tilt series | Stacks, tilt angles, dose files |
| CTF results | Defocus tables, STAR files, XML metadata |
| Alignment | IMOD, AreTomo, Warp and RELION results |
| Tomograms | Reconstructed volumes and geometry |
| Particles | Coordinates, orientations, particle tables |
| References | Density maps, templates, half-maps |
| Masks | Binary masks, soft masks, externally generated masks |
| Refinement results | Particle poses, refined geometry, trajectories |
| External projects | Supported collections of linked scientific results |

Each category should have its own validation requirements.

### 7.2 Importing previously processed results

Examples of proposed commands:

**Warp motion-corrected data**

```bash
wedge job import \
    --source warp \
    --type motion \
    --input ExistingWarpProject/
```

**IMOD alignment**

```bash
wedge job import \
    --source imod \
    --type alignment \
    --input ExistingIMODProject/
```

**AreTomo reconstruction**

```bash
wedge job import \
    --source aretomo \
    --type tomogram \
    --input ExistingAreTomoProject/
```

**RELION refinement results**

```bash
wedge job import \
    --source relion \
    --type refinement \
    --input Refine3D/job025/
```

The source adapter should understand the metadata conventions of the supported software version and identify the associated scientific dependencies.

### 7.3 Intelligent metadata recovery

I particularly agree with your suggestion that the import job should help with difficult metadata handling.

The import operation should be capable of:

1. Identifying recognized file formats and software versions.
2. Discovering associated metadata files.
3. Following references to dependent files.
4. Recovering scientific parameters and processing history.
5. Identifying missing or inconsistent metadata.
6. Matching imported results to existing Wedge records.
7. Requesting explicitly required information.
8. Validating the resulting scientific representation.
9. Publishing an immutable import revision.

Consider a RELION tomography project. Its `optimisation_set.star` can reference separate tomogram, particle and trajectory files. Different processing jobs may update different subsets of those files. The importer must understand these relationships to recover a coherent scientific state. [RELION tomography metadata documentation](https://relion.readthedocs.io/_/downloads/en/release-5.0/pdf/#page=136)

An illustrative import inspection might look like:

```text
WedgeTomo — Import inspection

Detected source       RELION
Detected data         Tomography refinement

Tomograms             24
Particles             18,452
Optics groups         2
Particle poses        Available
Particle trajectories Available
CTF parameters        Available

Missing dependencies
  2 referenced tomogram files

Unresolved metadata
  Original project location
  Coordinate mapping for one external volume

Import requires additional information.
```

Users should be able to provide missing metadata through CLI parameters or an optional guided import process.

The importer should distinguish recoverable omissions from scientifically ambiguous information.

### 7.4 Importing masks and references

Masks, templates and references require first-class support.

For example, a scientist may create a mask using ChimeraX, RELION, a custom Python script or another external application.

```bash
wedge job import \
    --type mask \
    --input ribosome_mask.mrc \
    --reference Import/job011
```

Or import an external density map:

```bash
wedge job import \
    --type reference \
    --input ribosome.mrc \
    --angpix 4
```

Wedge should inspect relevant properties, including:

- Volume dimensions.
- Voxel size.
- Coordinate origin.
- Axis orientation.
- Relationship to the intended reference.
- Mask value range and interpretation.
- Compatibility with the intended downstream operation.

If a mask requires resampling or repositioning, Wedge should identify the mismatch and offer an explicit, reproducible conversion where scientifically justified.

An import should never silently alter a mask to make it fit.

### 7.5 Import completeness

Some external data may be perfectly usable for one operation while lacking information required for another.

For example, an imported tomogram may be suitable for particle picking but lack the original tilt geometry required for subtomogram refinement.

Wedge should communicate this clearly.

```text
Imported tomogram

Visualization              Available
Particle picking           Available
Template matching          Available
Tilt-series reconstruction Missing source images
Geometry refinement        Missing alignment metadata
```

This allows scientists to work with useful data without fabricating unavailable metadata.

---

# Part V — Backend interoperability

## 8. Backend adapters

Each backend should have a dedicated adapter responsible for:

- Supported software versions.
- Executable discovery.
- Installation and dependency checks.
- Scientific capabilities.
- Parameter definitions.
- Metadata import.
- Metadata export.
- File preparation.
- Execution.
- Output interpretation.
- Scientific validation.
- Error reporting.

The architecture should avoid requiring individually maintained converters for every pair of software packages.

The common Wedge scientific model should provide the primary conversion pathway.

## 9. Compatibility matrices

An extensive compatibility investigation is required before claiming backend support.

### 9.1 Backend capability matrix

The following represents candidate research coverage. Compatibility remains to be established.

| Backend | Candidate operations |
|---|---|
| Warp / WarpTools | Motion correction, CTF, alignment handling, reconstruction, template matching |
| AreTomo3 | Motion correction, CTF, alignment, reconstruction |
| IMOD | Alignment, reconstruction, geometry manipulation |
| RELION | Motion correction, CTF workflows, alignment workflows, reconstruction, refinement |
| MotionCor3 | Motion correction |
| CTFFIND | CTF estimation |
| PyTom | Template matching and particle selection |
| Additional packages | Subject to investigation |

Research must determine whether each operation is independently accessible, internally coupled to other processing stages, or delegated to an external executable.

### 9.2 Interoperability matrix

Compatibility should be evaluated between specific processing results and downstream operations.

| Producer | Consumer | Primary investigation |
|---|---|---|
| Warp motion | AreTomo CTF | Image representation and dose weighting |
| AreTomo CTF | IMOD alignment | View identity and image relationships |
| IMOD alignment | RELION reconstruction | Coordinate transformations and origins |
| AreTomo alignment | Warp reconstruction | Global and local alignment representation |
| Warp alignment | IMOD reconstruction | Transform compatibility |
| RELION reconstruction | PyTom picking | Volume coordinates and sampling |
| PyTom picking | RELION refinement | Particle positions and orientations |
| External mask | RELION refinement | Reference frame and sampling |

The matrix should eventually become machine-readable so that the CLI can use it during job validation.

### 9.3 Compatibility classifications

| Classification | Meaning |
|---|---|
| 🟢 Verified | Experimentally demonstrated within declared conditions |
| 🟡 Conditional | Supported with specific documented restrictions |
| 🟠 Lossy | Requires an approximation or information loss |
| 🔴 Incompatible | Cannot preserve required scientific information |
| ⚪ Unverified | Insufficient evidence |

Compatibility must account for software versions, algorithms, parameter combinations, processing history and available metadata.

Lossy conversions require explicit scientific justification and user authorization.

### 9.4 User-facing compatibility checks

```bash
wedge job align \
    --input Import/job001 \
    --backend imod \
    --check
```

```bash
wedge compatibility
```

```bash
wedge compatibility \
    --input AlignTiltSeries/job005 \
    --operation reconstruct
```

These commands should help scientists identify available processing options and understand restrictions before committing computational resources.

---

# Part VI — Research and scientific verification

## 10. Mandatory research phase

The next development agent should conduct extensive research before implementing additional scientific adapters.

The existing reverse engineering should be treated as foundational evidence.

### 10.1 Existing research

The following repository resources must be reviewed and used.

| Research document | Primary relevance |
|---|---|
| [RELION_ALIGNMENT.md](../../../reverse_engineer/RELION_ALIGNMENT.md) | RELION geometry and alignment |
| [Warp findings](../../../SUMMARY.md#warp) | Warp metadata and alignment import |
| [ARETOMO_ALIGNMENT.md](../../../reverse_engineer/ARETOMO_ALIGNMENT.md) | AreTomo geometry and transformation models |
| [IMOD findings](../../../SUMMARY.md#imod) | IMOD alignment and reconstruction |
| [SCIPIONTOMO_METADATA.md](../../../reverse_engineer/SCIPIONTOMO_METADATA.md) | Scientific metadata abstractions |
| [NEXTPYP_ARCHITECTURE.md](../../../reverse_engineer/NEXTPYP_ARCHITECTURE.md) | Multi-package orchestration |
| [PYTOM_MATCH_PICK.md](../../../reverse_engineer/PYTOM_MATCH_PICK.md) | Template matching and particle interpretation |
| [RELAY_ARCHITECTURE.md](../../../reverse_engineer/RELAY_ARCHITECTURE.md) | Workflow architecture |
| [IMPLEMENTATION_READINESS.md](../../design/IMPLEMENTATION_READINESS.md) | Current implementation limitations |

The existing source trees under `reverse_engineer/external_source/` should remain read-only reference material.

### 10.2 Documentation acquisition

Where available and permitted, the future research agent should download and organize official documentation locally.

Suggested organization:

```text
reverse_engineer/
├── documentation/
│   ├── Warp/
│   ├── AreTomo/
│   ├── IMOD/
│   ├── RELION/
│   ├── PyTom/
│   ├── CTFFIND/
│   └── MotionCor/
├── external_source/
└── compatibility/
```

Record the original URL, software version, retrieval date and document identity.

Priority references include:

- [WarpTools tilt-series tutorial](https://warpem.github.io/user_guide/warptools/quick_start_warptools_tilt_series/)
- [WarpTools tilt-series command reference](https://warpem.github.io/warp/reference/warptools/api/tilt_series/)
- [RELION tomography import](https://relion.readthedocs.io/en/release-5.0/STA_tutorial/ImportTomo.html)
- [RELION tilt-image exclusion](https://relion.readthedocs.io/en/release-5.0/STA_tutorial/ExcludeTiltImages.html)
- [RELION tilt-series alignment](https://relion.readthedocs.io/en/release-5.0/STA_tutorial/AlignTiltSeries.html)
- [RELION particle picking](https://relion.readthedocs.io/en/release-5.0/STA_tutorial/ParticlePicking.html)
- [AreTomo3 source and documentation](https://github.com/czimaginginstitute/AreTomo3)

The repository already contains AreTomo3 2.2.0 and 2.3.0 PDF manuals.

### 10.3 Research requirements for each operation

The investigation should establish:

- Required inputs and metadata.
- Supported file formats.
- Independently executable processing stages.
- Native coordinate conventions.
- Parameter meanings, units and defaults.
- Intermediate file dependencies.
- Applied image corrections.
- Output metadata conventions.
- Unsupported geometries.
- Hardware requirements.
- Version-specific behavior.
- Scientifically valid conversion pathways.
- Known limitations and failure modes.

Documentation and source analysis should guide implementation. Actual executable testing is required before declaring support.

## 11. Scientific acceptance criteria

Every adapter and conversion pathway must be verified using appropriate numerical and experimental evidence.

Tests should include:

- Synthetic asymmetric calibration data.
- Known transformations and independently calculated expectations.
- Previously processed external datasets.
- Preserved tilt identities and exclusions.
- Coordinate round-trip tests.
- Incorrect pixel-size detection.
- Incorrect axis and handedness detection.
- Incompatible local alignment models.
- Missing metadata and conflicting metadata.
- Double correction detection.
- Multiple tilt series and branching workflows.
- Project relocation and missing external files.
- Comparison of native and Wedge-mediated executions.

The accepted Stage 1 synthetic demonstrations should remain regression tests.

The previously processed TS_1 dataset should be considered an early measured-data validation candidate, with its limitations documented.

---

# Part VII — Development roadmap

## 12. Phase A — macOS foundations

The immediate objective is to establish the architecture and scientist-facing experience before transferring development to the NVIDIA workstation.

| Milestone | Objective | Acceptance outcome |
|---|---|---|
| A0 | Research and compatibility assessment | Documented capabilities, constraints and evidence |
| A1 | Independent metadata model | Real experimental data represented without synthetic ground truth |
| A2 | Scientific revisions and relationships | Multiple inputs, collections, branches and assets |
| A3 | Scientist-facing CLI | Direct operation commands, parameters and folder connections |
| A4 | Import framework | Raw data, external results, masks and references |
| A5 | Backend adapter framework | Reusable conversion, validation and execution interfaces |
| A6 | CPU processing demonstration | Measured-data workflow executed through Wedge jobs |
| A7 | Portable development handoff | Reproducible Ubuntu installation and workstation transfer |

GPU-dependent operations should remain explicitly unverified until suitable hardware is available.

### Implementation evidence · 18 December 2026 UTC

See the [results summary](../../../SUMMARY.md#stage-2), [checklist](STAGE_2_DELIVERABLES.md) and [Ubuntu procedure](../../../STAGE_2_UBUNTU_QUICKSTART.md). The A7 verification record (local `evidence/stage-2/A7/README.md`) covers the release candidate (local `evidence/stage-2/A7/candidate.sha256`), P1 calibration (local `evidence/stage-2/A7/p1-pairs.log`) and a separate Ubuntu fit (local `evidence/stage-2/A7/ubuntu-fit.log`). The source distribution excludes experimental data. Keep the private projects (local `processed/stage-2/README.md`) separate.

| Milestone | Verdict | Accepted scope and evidence | Independent review |
|---|---|---|---|
| A0 | **PASS** | [Seven backends and eight proposed pairings](../../../reverse_engineer/compatibility/README.md), inventory and native probes (local `evidence/stage-2/A0/README.md`). | Assessment (local `evidence/stage-2/A0/review.md`) |
| A1 | **PASS** | [Measured profile](../../measured.md), 41-view record (local `evidence/stage-2/A1/TS_1.json`) and coordinate checks (local `evidence/stage-2/A1/coordinates.log`). | Candidate 2 (local `evidence/stage-2/A1/review2.md`) |
| A2 | **PASS** | [Independent revision roles](../../catalog.md), migration, branching and recovery (local `evidence/stage-2/A2/README.md`). | Candidate 2 (local `evidence/stage-2/A2/review2.md`) |
| A3 | **PASS** | [Direct commands, folder connections and saved configurations](../../jobs.md), history and cleanup (local `evidence/stage-2/A3/README.md`). | Candidate 5 (local `evidence/stage-2/A3/review5.md`) |
| A4 | **PASS** | [Input contracts](../../imports.md), acquisition, external result, reference and mask verification (local `evidence/stage-2/A4/README.md`). | Combined recheck (local `evidence/stage-2/A4/review6.md`) |
| A5 | **PASS** | [Measured CPU adapters](../../adapters.md), native fault replay (local `evidence/stage-2/A5/replay11.log`), cross-version checks (local `evidence/stage-2/A5/numpy.md`). | Candidate 6 (local `evidence/stage-2/A5/review6.md`) |
| A6 | **PASS** | TS_1 through project jobs (local `evidence/stage-2/A6/README.md`), two readers from one fit (local `evidence/stage-2/A6/final/comparison.json`), external alignment reuse (local `evidence/stage-2/A6/final/external.json`). | Candidate 2 (local `evidence/stage-2/A6/review2.md`) |
| A7 | **PASS** | 0.2.0 (local `dist/wedgetomo-0.2.0.tar.gz`), SHA-256 (local `dist/wedgetomo-0.2.0.tar.gz.sha256`), audit (local `evidence/stage-2/A7/audit.log`), Mac (local `evidence/stage-2/A7/mac-final.log`), emulated Ubuntu (local `evidence/stage-2/A7/ubuntu.log`), Mac to Linux (local `evidence/stage-2/A7/transfer-linux.log`), Linux to Mac (local `evidence/stage-2/A7/mac-receive.log`). | Final archive (local `evidence/stage-2/A7/review.md`) |

<details>
<summary>Candidate history, failed probes, corrective changes and reruns</summary>

**A0** · Inventory and baseline (local `evidence/stage-2/A0/README.md`), documentation (local `reverse_engineer/documentation/README.md`), [matrices and bounds](../../../reverse_engineer/compatibility/README.md), independent review (local `evidence/stage-2/A0/review.md`). Both CPU readers reproduced the retained TS_1 exports from the existing aligned pixels.

**A1** · [Field dictionary](../../measured.md), example and replay (local `evidence/stage-2/A1/README.md`), coordinate results (local `evidence/stage-2/A1/coordinates.log`), 140 tests (local `evidence/stage-2/A1/checks2.log`), isolated installs (local `evidence/stage-2/A1/install.md`). The first review (local `evidence/stage-2/A1/review.md`) identified conflicting asset roles. Independent re-review (local `evidence/stage-2/A1/review2.md`) passed the corrected candidate (local `evidence/stage-2/A1/candidate2.sha256`).

**A2** · [Catalog](../../catalog.md), replay (local `evidence/stage-2/A2/README.md`), first review (local `evidence/stage-2/A2/review.md`), correction (local `evidence/stage-2/A2/corrections.md`), 151 tests (local `evidence/stage-2/A2/checks2.log`), independent re-review (local `evidence/stage-2/A2/review2.md`) of candidate 2 (local `evidence/stage-2/A2/candidate2.sha256`).

**A3** · [Guide](../../jobs.md), replay (local `evidence/stage-2/A3/README.md`), two source-retention fixes (local `evidence/stage-2/A3/corrections.md`), candidate 3 (local `evidence/stage-2/A3/candidate3.sha256`), 163 tests (local `evidence/stage-2/A3/checks4.log`), independent review (local `evidence/stage-2/A3/review3.md`) including A2 and concurrent save/clear. Later job eligibility fields exposed a terminal regression (local `evidence/stage-2/A3/display.md`). The fixed commands (local `evidence/stage-2/A3/display-replay3.log`) passed. A further review (local `evidence/stage-2/A3/review4.md`) found an exposure label error (local `evidence/stage-2/A3/dose.md`). Candidate 5 (local `evidence/stage-2/A3/candidate5.sha256`) passed independent re-review (local `evidence/stage-2/A3/review5.md`).

**A4** · [Import contracts](../../imports.md), replay (local `evidence/stage-2/A4/README.md`), first review (local `evidence/stage-2/A4/review.md`), fixes (local `evidence/stage-2/A4/corrections.md`), second review (local `evidence/stage-2/A4/review2.md`), history fixes (local `evidence/stage-2/A4/corrections2.md`), third review (local `evidence/stage-2/A4/review3.md`), TIFF and map fixes (local `evidence/stage-2/A4/corrections3.md`), 267 tests (local `evidence/stage-2/A4/checks9.log`), replay (local `evidence/stage-2/A4/replay6.log`). Independent review of candidate 4 (local `evidence/stage-2/A4/review4.md`) passed including affected A1–A3. Big-endian BigTIFF is unsupported. Human output review (local `evidence/stage-2/A4/review5.md`) identified the prior-dose count label. Combined candidate 5 (local `evidence/stage-2/A3/candidate5.sha256`) passed independent re-review (local `evidence/stage-2/A4/review6.md`).

**A5** · Protocol (local `evidence/stage-2/A5/protocol.md`), replay (local `evidence/stage-2/A5/README.md`), first review (local `evidence/stage-2/A5/review.md`), diagnostic fixes (local `evidence/stage-2/A5/corrections.md`), second review (local `evidence/stage-2/A5/review2.md`), weight and path fixes (local `evidence/stage-2/A5/corrections2.md`), third review (local `evidence/stage-2/A5/review3.md`), joint bounds and program lookup (local `evidence/stage-2/A5/corrections3.md`), 339 tests (local `evidence/stage-2/A5/checks6.log`), full fault replay (local `evidence/stage-2/A5/replay9.log`). Human output findings (local `evidence/stage-2/A5/review4.md`) led to candidate 5 (local `evidence/stage-2/A5/candidate5.sha256`) with 344 checks (local `evidence/stage-2/A5/checks7.log`) and fault replay (local `evidence/stage-2/A5/replay10.log`). Independent review passed (local `evidence/stage-2/A5/review5.md`). The subsequent NumPy compatibility change (local `evidence/stage-2/A5/numpy.md`) on candidate 6 (local `evidence/stage-2/A5/candidate6.sha256`) passed independent re-review (local `evidence/stage-2/A5/review6.md`) after 354 native tests (local `evidence/stage-2/A7/checkout2.log`) and the revised replay (local `evidence/stage-2/A5/replay11.log`).

**A6** · Protocol (local `evidence/stage-2/A6/protocol.md`), fresh direct control (local `evidence/stage-2/A6/direct.log`), reproduction (local `evidence/stage-2/A6/README.md`), third JSON rehearsal (local `evidence/stage-2/A6/trial3.log`) including offline recovery. Retained human run (local `evidence/stage-2/A6/replay.log`) and numerical summary (local `evidence/stage-2/A6/final/summary.json`) passed. Preview recheck (local `evidence/stage-2/A6/recheck.log`) and independent-run comparison (local `evidence/stage-2/A6/repeat.log`) passed. Candidate manifest (local `evidence/stage-2/A6/candidate.sha256`). Array compatibility replay (local `evidence/stage-2/A6/numpy.log`) and comparison to the retained projects (local `evidence/stage-2/A6/repeat-numpy.log`) passed on candidate 2 (local `evidence/stage-2/A6/candidate2.sha256`). The first independent review (local `evidence/stage-2/A6/review.md`) passed. Independent re-review (local `evidence/stage-2/A6/review2.md`) verified both projects, the P1 workflow, preservation of the retained files and all prerequisites.

**A7** · Ubuntu regression pilot (local `evidence/stage-2/A7/pilot3.log`), measured pilot (local `evidence/stage-2/A7/measured-pilot3.log`) and [CPU recipe](../../ubuntu-cpu.md). First packaged trial (local `evidence/stage-2/A7/mac-pilot.log`), second trial with 343 passing tests (local `evidence/stage-2/A7/mac-pilot2.log`) and external audit (local `evidence/stage-2/A7/pilot-audit.log`). Ubuntu source build (local `evidence/stage-2/A7/compilecpu.log`) passed. Transfer checks (local `evidence/stage-2/A7/transfer-protocol.md`), 349 tests (local `evidence/stage-2/A7/checkout.log`), clean package rehearsal (local `evidence/stage-2/A7/mac-pilot4.log`) and damage tests (local `evidence/stage-2/A7/damage-pilot.log`). Pilot transfer from Mac (local `evidence/stage-2/A7/transfer-pilot.log`) passed. Updated code (local `evidence/stage-2/A7/checkout2.log`) passed 354 native tests. Trial 5 passed on Mac 3.11 (local `evidence/stage-2/A7/mac-311-2.log`) and 3.14 (local `evidence/stage-2/A7/mac-314-2.log`), including the external audit (local `evidence/stage-2/A7/pilot-audit5.log`) and baseline preservation (local `evidence/stage-2/A7/integrity-trial.log`). The final archive (local `dist/wedgetomo-0.2.0.tar.gz`) matches those bytes. Candidate (local `evidence/stage-2/A7/candidate.sha256`), build (local `evidence/stage-2/A7/build.log`) and external audit (local `evidence/stage-2/A7/audit.log`). Reproduced archive (local `evidence/stage-2/A7/reproduce.log`) and final damage checks (local `evidence/stage-2/A7/damage.log`).

</details>

### 12.1 Proposed macOS completion demonstration

A useful foundation milestone would be the ability to execute a workflow resembling:

```bash
wedge project create TestProject
cd TestProject

wedge job import \
    --type tilt-series \
    --input ../Data/TS_1/

wedge job align \
    --input Import/job001 \
    --backend imod

wedge job reconstruct \
    --input AlignTiltSeries/job002 \
    --backend imod

wedge job reconstruct \
    --input AlignTiltSeries/job002 \
    --backend relion

wedge job list
```

This should demonstrate real experimental data moving through the project system, preserving metadata and producing independently validated reconstruction results within the supported scope.

It should also demonstrate importing an external result and connecting it to an eligible downstream operation.

## 13. Phase B — NVIDIA workstation and WSL Ubuntu

Once the foundations are established, development should move to the user's PC.

The next phase should investigate and establish:

- WSL Ubuntu installation and compatibility.
- NVIDIA GPU availability.
- CUDA and backend-specific dependency requirements.
- Linux filesystem performance and project storage.
- WarpTools execution.
- AreTomo3 execution.
- GPU-accelerated motion correction.
- CTF estimation.
- GPU reconstruction.
- Template matching.
- GPU resource selection and monitoring.
- Cross-backend processing verification.

The suitability of WSL for each individual package must be verified experimentally. Any limitations requiring native Linux or alternative deployment arrangements should be reported before changing operating requirements.

## 14. Phase C — Complete preprocessing pipeline

The target demonstration is a real experimental dataset processed from raw acquisition through particle picking, using multiple independently selected computational backends.

This phase should demonstrate:

- Multiple tilt-series processing.
- Raw movie import.
- Motion correction.
- CTF estimation and refinement.
- Image and series exclusions.
- Alignment.
- Handedness assessment.
- Reconstruction.
- Template matching and particle picking.
- Export to external refinement packages.
- Import of externally processed results.

## 15. Phase D — Subtomogram averaging and refinement

The architecture should ultimately support:

- Particle import and export.
- Particle extraction.
- Reference and mask management.
- Half-set preservation.
- Subtomogram averaging.
- Classification.
- Alignment and orientation refinement.
- CTF refinement.
- Tilt geometry refinement.
- Iterative processing.
- External refinement result import.

The import framework and multi-input metadata architecture should be designed with these requirements in mind from the beginning.

---

# Part VIII — Instructions for future development agents

## 16. Engineering expectations

Future implementation should:

1. Preserve the accepted Stage 1 baseline and evidence.
2. Review existing architecture decisions and implementation-readiness findings.
3. Reuse existing job management, provenance, storage and scientific services wherever appropriate.
4. Investigate scientific compatibility before implementing conversions.
5. Keep backend-specific knowledge isolated within adapters.
6. Maintain a thin CLI over reusable application services.
7. Preserve native scientific files and original inputs.
8. Use typed, runtime-validated scientific representations.
9. Maintain explicit version and capability records.
10. Independently verify consequential numerical and interoperability claims.
11. Maintain documentation and reproducible examples as development progresses.
12. Obtain independent milestone reviews under the repository instructions and the Scientific Review Boundaries. Check the remaining rounds before each assignment.

The implementation should distinguish between foundational architecture, demonstrated scientific support and planned future capabilities.

---

## 17. Decisions established through discussion

| Decision | Status |
|---|---|
| Scientist-facing command-line interface | Agreed |
| `wedge job <operation>` syntax | Agreed |
| Folder-based connections preferred | Agreed |
| Job-number shorthand supported | Agreed |
| RELION-style project organization | Agreed |
| Scientific parameter exposure | Agreed |
| Automatic metadata inheritance | Agreed |
| Independent Wedge metadata system | Agreed |
| Dedicated backend conversion adapters | Agreed |
| Cross-package processing | Agreed |
| Compatibility matrices | Agreed |
| External processing result import | Agreed |
| Mask and reference import | Agreed |
| Extensive use of existing reverse engineering | Agreed |
| Documentation acquisition during research | Agreed |
| Initial macOS foundation development | Agreed |
| Subsequent NVIDIA WSL Ubuntu development | Agreed |
| Exact backend compatibility | Requires investigation |
| Detailed metadata schema | Requires design |
| Exact CLI flags and milestone boundaries | Proposed |
| Implementation authorization | Started on user request, 18 December 2026 UTC |
