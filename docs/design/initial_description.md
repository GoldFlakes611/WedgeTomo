# WedgeTomo — Project Vision and Requirements

## 1. Project overview

WedgeTomo (Wedge) is a unified cryo-electron tomography (cryo-ET) processing platform designed to simplify, integrate and automate scientific workflows across existing computational software packages.

The long-term objective is to provide a processing experience comparable to cryoSPARC, but specifically designed for cryo-ET, with independent scientific metadata, interchangeable computational backends, a browser-based graphical interface, distributed computing and eventually native scientific algorithms.

Currently, cryo-ET processing often requires researchers to manually operate several independent software packages, convert metadata between incompatible formats, manage computational resources and resolve differences in scientific conventions. WedgeTomo aims to eliminate these unnecessary barriers while preserving the flexibility and scientific capabilities of the underlying software.

Initially, WedgeTomo will function as an orchestration and scientific interoperability platform. Over time, it may evolve into a fully independent cryo-ET processing package with its own computational algorithms.

## 2. Scientific workflow

The eventual platform should support the complete cryo-ET processing workflow:

1. Import raw tilt-series movies directly from the microscope.
2. Motion correction.
3. CTF estimation.
4. Tilt-series alignment.
5. Tomogram reconstruction.
6. Tomogram denoising and filtering.
7. Template matching.
8. Particle picking and inspection.
9. Particle extraction.
10. Subtomogram averaging.
11. Particle classification.
12. Particle and imaging geometry refinement.
13. Iterative refinement and reconstruction workflows.

Processing operations should be defined independently of the software packages that execute them.

For example, a researcher should be able to perform motion correction using Warp, align tilt series using IMOD, reconstruct tomograms using RELION, perform template matching using PyTom and subsequently perform particle refinement using RELION and M.

The user should not need to manually convert metadata or understand the internal file conventions of every package.

## 3. Computational backends

WedgeTomo will initially integrate established cryo-ET software, including:

- IMOD
- AreTomo3
- Warp
- RELION
- M
- PyTom Match Pick

Additional software packages may be integrated in the future.

These packages should primarily be treated as computational backends that receive scientific inputs, execute a requested operation and return results.

WedgeTomo should directly integrate the underlying computational software where practical rather than unnecessarily invoking one package through another package's wrapper.

Users should be able to select alternative backends for the same scientific operation, provided that the requested operation and scientific representation are supported.

Backend-specific scientific capabilities and processing parameters should remain accessible. WedgeTomo should not achieve simplicity by unnecessarily restricting the functionality of the underlying software.

## 4. Independent scientific metadata

The most important architectural principle of WedgeTomo is that it must maintain its own independent canonical scientific metadata system.

External packages must not serve as the authoritative storage mechanism for scientific metadata.

WedgeTomo should independently maintain information including:

- Project and dataset identities.
- Tilt-series and individual exposure identities.
- Acquisition chronology.
- Microscope and detector parameters.
- Pixel and voxel calibration.
- Radiation exposure and accumulated dose.
- Motion correction parameters and trajectories.
- CTF estimates and associated scientific models.
- Nominal and refined tilt angles.
- Tilt-axis orientations.
- Global and local alignment transformations.
- Projection geometry.
- Included and excluded views.
- Coordinate frames and spatial transformations.
- Image and volume dimensions.
- Applied pixel-processing operations.
- Tomogram reconstruction metadata.
- Particle coordinates and orientations.
- Extraction and refinement metadata.
- Scientific provenance and dataset relationships.

Scientific metadata should accumulate throughout processing without unnecessarily overwriting previous scientific results.

Multiple alignment solutions, CTF estimates, reconstructions and refinements should be able to coexist for the same underlying scientific data.

Scientific identities must be independent of filenames, directory structures, row positions and stack indices.

The metadata system must distinguish between a physical scientific object, its digital representations and different scientific interpretations of that object.

For example, an individual tilt exposure may have an original movie, a motion-corrected image, a dose-weighted image and an aligned image. All of these representations must remain associated with the same underlying exposure identity while maintaining their own coordinate frames and processing histories.

## 5. Scientific interoperability

WedgeTomo should maintain an independent interoperability library capable of translating between canonical scientific metadata and the native representations required by external processing packages.

Rather than implementing a separate converter between every possible pair of packages, external formats should be imported into and exported from WedgeTomo's canonical representation.

Native formats may include STAR, XML, ALN, XF, MDOC and other scientific metadata formats.

A user should be able to align a tilt series using IMOD or AreTomo3, then reconstruct it using any scientifically compatible reconstruction backend without manually converting alignment metadata.

Scientific interoperability must account for differences in:

- Coordinate systems.
- Axis order and handedness.
- Rotation conventions.
- Transformation direction.
- Physical units.
- Pixel and voxel origins.
- Binning and sampling.
- Tilt-angle ordering.
- Acquisition ordering.
- Excluded views.
- Applied versus unapplied transformations.
- Global versus local alignment.
- CTF and dose-weighting conventions.

WedgeTomo must not silently discard scientific information to make incompatible processing operations appear compatible.

Conversions should be explicitly classified according to whether they preserve scientific meaning, require additional processing, introduce approximations or are unsupported.

Original native metadata should be preserved for reproducibility, diagnostics and future reinterpretation, but should not supersede the canonical scientific representation.

## 6. Scientific correctness and validation

Scientific correctness is a primary requirement.

A successful process exit or the presence of an output file is insufficient to establish that a scientific operation succeeded.

WedgeTomo must independently validate processing inputs and outputs before accepting and publishing scientific results.

Validation should address:

- Scientific identity and row associations.
- Expected dataset membership.
- Metadata completeness.
- Numerical validity.
- Physical units and coordinate conventions.
- Geometric consistency.
- Artifact existence and integrity.
- Output dimensions and sampling.
- Backend compatibility.
- Processing provenance.
- Partial, stale or contradictory outputs.

Transformations must be distinguished from their application to image pixels. WedgeTomo must prevent accidental double application of alignment, motion correction, dose weighting and other corrections.

Published scientific results should be immutable and versioned.

Downstream processing operations must reference exact scientific dataset versions rather than ambiguous references to the latest outputs of another job.

Cross-backend interoperability should be verified using numerical ground truth, synthetic datasets, actual downstream software readers and eventually real biological datasets.

## 7. Project and job management

WedgeTomo should provide project, workspace and job management inspired by cryoSPARC.

Every project should maintain a monotonically increasing sequence of human-readable job IDs, such as J001, J002 and J003.

Job IDs must never be reused, even after a job is deleted.

Users should be able to:

- Create jobs.
- Configure processing parameters.
- Connect scientific inputs and outputs.
- Queue jobs.
- Monitor jobs.
- Cancel jobs.
- Clear job outputs.
- Modify and re-queue existing jobs.
- Clone jobs.
- Delete jobs.
- Inspect historical processing results.

Clearing and re-queuing an existing job should preserve its original job ID.

Internally, WedgeTomo should distinguish between the permanent job identity, editable job configuration, individual execution attempts and published scientific results.

Each execution attempt should preserve its exact scientific inputs, requested parameters, effective parameters, native commands, software versions, logs and resulting scientific metadata.

Deleting a job should remove it from the active workspace while preserving an appropriate historical record.

## 8. Artifact management and data retention

Scientific metadata retention should be independent of physical artifact retention.

Large cryo-ET datasets can consume substantial amounts of storage. Users must be able to remove unnecessary intermediate images, extracted particles, tomograms and other large artifacts without losing the scientific history associated with those files.

WedgeTomo should understand the dependencies between scientific datasets and their physical artifacts.

Clearing or deleting a job should account for downstream jobs that depend on its outputs. Users should be informed when removing an artifact would make subsequent processing impossible or require regeneration.

Previously published scientific results must not be silently overwritten when a job is re-executed.

The system should distinguish between available, missing, intentionally removed, archived and corrupted artifacts.

Scientific provenance, processing parameters and historical identities should remain available even when their associated physical data has been removed.

## 9. Processing parameters

Scientific processing jobs often require numerous parameters, many of which are specific to the selected computational backend.

WedgeTomo must provide a comprehensive, structured parameter system rather than oversimplified commands that conceal important scientific options.

Parameters should distinguish between:

- Inherited scientific metadata.
- Common scientific processing parameters.
- Backend-specific processing parameters.
- Computational resource and execution parameters.

Parameter definitions should support data types, physical units, default values, descriptions, constraints, enumerations, parameter groups, advanced settings, conditional visibility and dependencies between parameters.

The same parameter definitions and validation rules should be usable by the CLI, future graphical interface and future programmatic interfaces.

Requested parameters, effective parameters and exact backend-native parameters should be preserved independently for reproducibility.

## 10. Command-line interface

WedgeTomo should initially be developed as an installable standalone command-line application.

The CLI should primarily use structured configuration files and persistent job configurations rather than requiring scientists to manually enter dozens of command-line flags.

It should support job configuration template generation, parameter inspection, scientific metadata inspection, validation, execution and job management.

The CLI should remain a permanent component of WedgeTomo, even after the graphical interface is introduced.

It should be useful for scientific debugging, automated testing, scripting, headless processing and integration with other software.

Scientific and processing logic should not be embedded exclusively within the CLI.

## 11. Graphical user interface

The eventual graphical interface should be browser-based and provide a processing experience comparable to cryoSPARC.

It should support:

- Project and workspace management.
- Graphical processing workflows.
- Job creation and configuration.
- Selection of computational backends.
- Dynamic parameter forms.
- Connections between scientific input and output datasets.
- Job execution and monitoring.
- Scientific metadata inspection.
- Processing logs and diagnostic information.
- Interactive tilt-series visualization.
- Motion correction and CTF diagnostic plots.
- Alignment diagnostics.
- Tomogram visualization.
- Particle picking and inspection.
- Refinement and classification results.
- Interactive scientific quality control.

Where supported by the computational backend, scientific progress, plots, intermediate maps and diagnostic information should become available while jobs are running.

The interface should provide straightforward access to commonly used processing parameters while retaining advanced controls for experienced researchers.

The graphical interface should share application services, scientific logic and validation with the CLI rather than implementing separate processing behavior.

## 12. HPC and distributed computing

WedgeTomo should eventually support institutional high-performance computing environments through SLURM.

Users should be able to configure computational lanes, similar to cryoSPARC, and choose whether jobs execute locally or on an HPC cluster.

The execution architecture should support:

- Local CPU and GPU execution.
- SLURM submission.
- Configurable CPU, GPU, memory and time allocations.
- Multiple computational lanes.
- Independent scientific tasks distributed across GPUs and compute nodes.
- Multi-node processing where supported by the computational backend.
- Job monitoring and cancellation.
- Failure recovery and task retries.
- Scheduler reconciliation following application restarts.

Scientific task identities should be independent of scheduler job IDs and physical worker allocations.

Computational workers should not independently control the authoritative scientific metadata database.

WedgeTomo should support deployment on institutional infrastructure, allowing researchers to access the graphical interface remotely, including through SSH tunneling where appropriate.

## 13. Programmatic interfaces and AI integration

The eventual platform should provide programmatic access to scientific metadata, processing operations and project management.

A future MCP server could allow AI agents to interact with WedgeTomo directly, including inspecting scientific results, configuring jobs, constructing workflows, monitoring execution and suggesting subsequent processing operations.

All interfaces should share the same scientific validation, parameter definitions, permissions and application services.

AI integration should be optional and should not be required for normal scientific processing.

## 14. Installation and documentation

Ease of installation, configuration and use is a major design priority.

WedgeTomo should be practical for academic laboratories without requiring extensive systems administration knowledge.

Installation should be as straightforward as possible, with clearly documented dependencies and computational backend requirements.

The system should provide diagnostic tools for identifying missing software, incompatible versions, configuration problems and unavailable computational resources.

Documentation should be transparent about:

- Scientific conventions.
- Metadata representations.
- Supported processing operations.
- Backend compatibility.
- Computational parameters.
- Native commands.
- Installation and configuration.
- Known limitations.
- Validation procedures.
- Software version compatibility.

The platform should avoid unnecessary infrastructure and mandatory dependencies that do not provide meaningful scientific or operational benefits.

## 15. Initial development scope

The first version of WedgeTomo should have a deliberately restricted scientific scope.

Its primary objective is to import prepared tilt series, perform tilt-series alignment and reconstruct tomograms using interchangeable computational backends.

Initial functionality should include:

- Independent canonical metadata storage.
- Scientific identities and dataset versioning.
- Coordinate frames and geometry handling.
- Prepared tilt-series import.
- Configuration-driven processing jobs.
- Persistent job IDs and execution history.
- Scientific interoperability.
- Local execution.
- IMOD alignment.
- IMOD reconstruction.
- Cross-backend reconstruction.
- Additional AreTomo3, RELION and Warp integrations as their scientific contracts are qualified.
- Scientific validation and reproducible testing.
- Installation and documentation.

Initially, motion correction can be assumed to have already been performed. Existing CTF information can be imported where required.

The first major scientific milestone is to reconstruct the same tilt series using two different reconstruction packages from one independently maintained canonical alignment solution.

Sophisticated subtomogram averaging, classification, particle refinement, advanced visualization and native computational algorithms are outside the initial development scope.

## 16. Existing research

Eight dedicated reverse-engineering investigations have been conducted to establish the scientific and engineering foundations of WedgeTomo.

- R1 — RELION alignment and metadata interoperability.
- R2 — Warp alignment import and geometry.
- R3 — AreTomo3 alignment representation and export behavior.
- R4 — IMOD alignment and reconstruction.
- R5 — PyTom Match Pick and particle interoperability.
- R6 — Relay application architecture and execution management.
- R7 — nextPYP distributed execution, monitoring and recovery.
- R8 — ScipionTomo scientific metadata and object modeling.

These investigations include source analysis, mathematical derivations, synthetic datasets, experimental fixtures, runtime tests and independent verification where available.

The reports establish important scientific conventions, integration requirements, architectural patterns and failure modes. They also document limitations and unverified capabilities that must not be mistaken for established interoperability.

The research phase is substantially complete. Remaining uncertainties should generally be resolved through targeted investigation and experimentation during development.

## 17. Long-term architectural philosophy

WedgeTomo should be modular, extensible, scientifically rigorous and relatively simple to maintain.

Its scientific metadata, geometry, processing parameters, interoperability, execution, artifact management and user interfaces should have clearly defined responsibilities.

The architecture should enable incremental development without requiring the entire future platform to be implemented in advance.

External computational backends should eventually be replaceable with native WedgeTomo algorithms without requiring fundamental changes to project management, scientific metadata or user interfaces.

The overarching principle is that external software determines how a computation is performed, while WedgeTomo independently determines what the scientific data means and how it relates to the rest of the processing workflow.
