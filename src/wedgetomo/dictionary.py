"""Searchable scientific field definitions shared by the CLI and Python services."""

from typing import Literal

from .geometry import require
from .measured import Name, Record

Scope = Literal["series", "view", "job", "model"]
Group = Literal[
    "series",
    "acquisition",
    "motion",
    "optics",
    "alignment",
    "reconstruction",
    "qc",
    "lineage",
    "conversions",
    "native",
]


class Field(Record):
    key: Name
    group: Group
    scope: Scope
    path: Name
    meaning: Name
    unit: Name
    convention: Name


class Catalog(Record):
    format: Literal["wedge.field-dictionary/1"] = "wedge.field-dictionary/1"
    fields: tuple[Field, ...]


# A path is relative to the specified scope. Display and lookup use this one
# registry. Field keys are stable even where native terms differ across tools.
def _group(
    group: Group, scope: Scope, *rows: tuple[str, str, str, str, str]
) -> tuple[Field, ...]:
    return tuple(
        Field(
            key=group + "." + key,
            group=group,
            scope=scope,
            path=path,
            unit=unit,
            meaning=meaning,
            convention=convention,
        )
        for key, path, unit, meaning, convention in rows
    )


FIELDS = (
    *_group(
        "series",
        "series",
        (
            "id",
            "series",
            "identifier",
            "Identity within this job",
            "Use the revision and series together",
        ),
        (
            "schema",
            "schema_id",
            "version",
            "Scientific record schema",
            "Unknown series formats require a newer reader",
        ),
        (
            "stage",
            "stage",
            "state",
            "Recorded processing state",
            "Processing still requires an eligible operation",
        ),
        (
            "coordinates",
            "coordinates",
            "convention",
            "Physical coordinate system",
            "XYZ order, positive tilt sends depth toward X",
        ),
        (
            "frame",
            "frame",
            "px, Å/px",
            "Detector or view grid",
            "Zero-based column and stored row, centered samples",
        ),
        (
            "included",
            "included",
            "view IDs",
            "Ordered selected projections",
            "Exclusions remain in the view inventory",
        ),
        (
            "views",
            "views",
            "records",
            "Exposure records in storage order",
            "Join by view ID, never by angle alone",
        ),
        (
            "gaps",
            "gaps",
            "reasons",
            "Known limitations of this series",
            "Empty does not imply complete evidence",
        ),
        (
            "models",
            "models.items",
            "records",
            "Named scientific models and array references",
            "Read family, revision, frame and domain before use",
        ),
    ),
    *_group(
        "series",
        "view",
        (
            "view_id",
            "id",
            "identifier",
            "Stable exposure view key",
            "Unique within the member",
        ),
        ("section", "section", "index", "Section in stored view order", "Zero based"),
        (
            "tilt_order",
            "tilt_order",
            "rank",
            "Tilt ordering index",
            "Zero based, distinct from acquisition order",
        ),
        (
            "exclusion",
            "exclusion",
            "reason",
            "Reason to omit a view",
            "A null value denotes an included view",
        ),
        (
            "image",
            "image",
            "asset role",
            "Source image for this projection",
            "Record may instead refer to a stack section",
        ),
        (
            "plane_sha256",
            "plane_sha256",
            "SHA-256",
            "Digest of the decoded image plane",
            "Only when the input profile defines a plane digest",
        ),
    ),
    *_group(
        "acquisition",
        "series",
        (
            "detector",
            "acquisition.detector_xy",
            "px",
            "Original detector dimensions",
            "X then Y, before preparation",
        ),
        (
            "sampling",
            "acquisition.sampling",
            "Å/px",
            "Original sampling and its evidence",
            "Keep assumed and overridden values distinct",
        ),
        (
            "prepared",
            "acquisition.prepared",
            "Å/px",
            "Sampling of prepared images",
            "Includes any recorded binning",
        ),
        (
            "binning",
            "acquisition.binning",
            "ratio",
            "Preparation binning factor",
            "Output pitch divided by input pitch",
        ),
        (
            "gain",
            "gain",
            "record",
            "Detector gain and normalization",
            "Transpose before column and row flips",
        ),
        (
            "window",
            "window",
            "record",
            "Detector window and coordinate offset",
            "Retain the original frame and binning",
        ),
        (
            "readout",
            "acquisition.readout",
            "record",
            "Electron event grouping and totals",
            "Only for the named detector profile",
        ),
    ),
    *_group(
        "acquisition",
        "view",
        (
            "exposure",
            "exposure",
            "identifier",
            "Acquisition exposure key",
            "A retake keeps a separate ID",
        ),
        (
            "order",
            "acquisition",
            "rank",
            "Acquisition sequence number",
            "Preserved source rank, includes excluded exposures",
        ),
        (
            "time",
            "acquired_local",
            "ISO local",
            "Recorded acquisition time",
            "No inferred time zone",
        ),
        (
            "nominal",
            "nominal_deg",
            "deg",
            "Reported tilt before refinement",
            "Source convention retained",
        ),
        (
            "frames",
            "frames",
            "record",
            "Original frame count and group assignment",
            "Frame intervals are half open",
        ),
        (
            "dose",
            "dose_e_A2",
            "e⁻/Å²",
            "Exposure of this view",
            "Not the cumulative dose",
        ),
        (
            "prior_dose",
            "prior_e_A2",
            "e⁻/Å²",
            "Dose accumulated before this exposure",
            "Acquisition order, includes omitted views",
        ),
        (
            "dose_evidence",
            "dose_evidence",
            "record",
            "Origin of the dose convention",
            "Unknown exposure is distinct from zero exposure",
        ),
    ),
    *_group(
        "motion",
        "view",
        (
            "state",
            "motion_state",
            "state",
            "Availability of motion measurements",
            "An average alone cannot identify a trajectory",
        ),
        (
            "trajectory",
            "motion",
            "Å",
            "Motion samples or spline data",
            "Time, Y, X, XY with explicit direction and boundary",
        ),
    ),
    *_group(
        "motion",
        "model",
        (
            "grid",
            "parameters",
            "Å",
            "Temporal and spatial trajectory nodes",
            "Use declared frame, group, seconds or normalized time",
        ),
    ),
    *_group(
        "optics",
        "series",
        (
            "voltage",
            "optics.voltage_kV",
            "kV",
            "Microscope accelerating potential",
            "Physical value distinct from a backend bypass flag",
        ),
        (
            "cs",
            "optics.cs_mm",
            "mm",
            "Spherical aberration coefficient",
            "Use physical units before CTF evaluation",
        ),
        (
            "amplitude_contrast",
            "optics.amplitude_contrast",
            "fraction",
            "Amplitude contrast",
            "Unit interval",
        ),
        (
            "defocus_hand",
            "optics.defocus_hand",
            "hand",
            "Sign convention of defocus gradient",
            "Separate from absolute specimen hand",
        ),
        (
            "specimen_hand",
            "optics.specimen_hand",
            "hand",
            "Handedness of specimen",
            "Do not infer from image correlation",
        ),
        (
            "hand_evidence",
            "hand_evidence",
            "records",
            "Recorded evidence for hand",
            "Applies only to the stated convention",
        ),
    ),
    *_group(
        "optics",
        "view",
        ("defocus_u", "focus.u_A", "Å", "Principal U defocus", "Positive underfocus"),
        (
            "defocus_v",
            "focus.v_A",
            "Å",
            "Principal V defocus",
            "Positive underfocus, perpendicular to U",
        ),
        (
            "azimuth",
            "focus.azimuth_deg",
            "deg",
            "Astigmatism angle of U",
            "From column toward row, modulo 180",
        ),
        (
            "phase",
            "focus.phase_rad",
            "rad",
            "Phase shift of the CTF",
            "Do not treat degrees as radians",
        ),
        (
            "gradient",
            "focus.gradient_A_per_A",
            "Å/Å",
            "Defocus gradient",
            "Column and row components",
        ),
        (
            "evidence",
            "focus.evidence",
            "asset role",
            "Source of the CTF estimate",
            "Estimation does not imply correction",
        ),
    ),
    *_group(
        "optics",
        "model",
        (
            "surface",
            "parameters",
            "Å, deg, rad",
            "Defocus surfaces and phase",
            "Time, Y, X, U and V in positive underfocus convention",
        ),
    ),
    *_group(
        "alignment",
        "series",
        (
            "axis",
            "axis_deg",
            "deg",
            "Series tilt axis",
            "Consult native fit convention before transfer",
        ),
        (
            "fit",
            "fit",
            "record",
            "Fit method, producer and references",
            "Patch tracking need not imply a local transform",
        ),
        (
            "tracks",
            "tracks",
            "px",
            "Sparse original marker or patch observations",
            "Track index, view index, column, row and optional confidence",
        ),
        (
            "stack_ids",
            "stack_ids",
            "view IDs",
            "Order of original stack sections",
            "Identity includes exclusions",
        ),
        (
            "aligned_ids",
            "aligned_ids",
            "view IDs",
            "Order of resampled sections",
            "Do not apply a recorded transform again",
        ),
        (
            "unlocated",
            "unlocated",
            "records",
            "Coefficients with unavailable source grid",
            "Inspection only",
        ),
    ),
    *_group(
        "alignment",
        "view",
        (
            "effective_tilt",
            "effective_deg",
            "deg",
            "Effective projection angle",
            "Distinct from nominal tilt",
        ),
        (
            "projection",
            "projection_A",
            "Å",
            "Specimen to detector projection",
            "Row-major 2 by 4 on centered XYZ and a homogeneous one",
        ),
        (
            "state",
            "transform_state",
            "state",
            "Availability of the original physical transform",
            "Missing geometry blocks reuse",
        ),
        (
            "transform",
            "transform",
            "record",
            "Original forward transform and any local displacement",
            "Use the named refined model where supplied",
        ),
        (
            "confidence",
            "confidence",
            "fraction",
            "View confidence when reported",
            "Unit interval",
        ),
    ),
    *_group(
        "alignment",
        "model",
        (
            "mapping",
            "parameters",
            "px, Å, deg",
            "Refined physical mapping, metric and local residual",
            "Forward source to target, residual sampled at source",
        ),
        (
            "refinement",
            "parameters",
            "Å, deg",
            "Refined tilt, axis and roll",
            "Right-handed XYZ, positive depth toward X",
        ),
        (
            "rejections",
            "parameters",
            "indices",
            "Observation mask and rejection reasons",
            "Zero-based row indices, one means rejected",
        ),
    ),
    *_group(
        "reconstruction",
        "series",
        (
            "volume",
            "volume",
            "record",
            "Primary reconstructed density",
            "Referenced asset and processing history",
        ),
        (
            "shape",
            "volume.shape_xyz",
            "voxels",
            "Physical grid dimensions",
            "XYZ order",
        ),
        (
            "sampling",
            "volume.voxel_A",
            "Å/voxel",
            "Sampling by physical axis",
            "XYZ order",
        ),
        (
            "origin",
            "volume.origin_A",
            "Å",
            "Physical position of the first sample",
            "Voxel center, no implicit zero",
        ),
        (
            "axes",
            "volume.axes_crs",
            "indices",
            "Physical axes of columns, rows and sections",
            "Signed permutation of 1, 2 and 3 for X, Y and Z",
        ),
        (
            "filter",
            "volume.filter",
            "description",
            "Reconstruction filter",
            "No assumed transfer function",
        ),
        (
            "algorithm",
            "volume.algorithm",
            "name",
            "Reconstruction method",
            "Preserve reported producer settings",
        ),
        (
            "weighting",
            "volume.weighting",
            "description",
            "Applied volume weighting",
            "Distinct from estimated weights",
        ),
        (
            "parents",
            "volume.parents",
            "SHA-256",
            "Evidence underpinning the volume",
            "Recorded upstream digests",
        ),
        (
            "associated",
            "associated",
            "records",
            "Additional linked volumes",
            "Each has its own physical frame",
        ),
    ),
    *_group(
        "reconstruction",
        "model",
        (
            "view_weight",
            "parameters",
            "fraction",
            "Radial weighting of a single projection",
            "Frequency in cycles per Å, preserve branch and application state",
        ),
    ),
    *_group(
        "qc",
        "series",
        (
            "metrics",
            "metrics",
            "per metric",
            "Quality values with population, method and uncertainty",
            "Keep units, denominators and explicit limits",
        ),
        (
            "definitions",
            "models.definitions",
            "records",
            "Definition and linked evidence for a metric",
            "Metric indices are zero based",
        ),
    ),
    *_group(
        "lineage",
        "series",
        (
            "corrections",
            "history",
            "ordered records",
            "Processing and correction ledger",
            "Estimated, requested, applied and unknown are separate states",
        ),
        (
            "relationships",
            "models.relationships",
            "records",
            "Operations joining inputs, outputs and models",
            "Use local asset roles, independent of their paths",
        ),
        (
            "assets",
            "assets",
            "records",
            "Files related to this series",
            "A digest identifies content and a role identifies use",
        ),
    ),
    *_group(
        "lineage",
        "job",
        (
            "source",
            "source",
            "IDs",
            "Current project, job, attempt and revision",
            "Immutable publication identity",
        ),
        (
            "pins",
            "pins",
            "IDs and SHA-256",
            "Direct input revisions",
            "Role-qualified input identities",
        ),
        (
            "origins",
            "transferred_from",
            "IDs",
            "Identities preserved across transfers",
            "Oldest first",
        ),
        (
            "upstream",
            "upstream",
            "records",
            "Earlier producers in transfer order",
            "Separate from the current import",
        ),
        (
            "outputs",
            "outputs",
            "records",
            "Recorded job artifacts",
            "Portable locators need a selected root",
        ),
        (
            "missing",
            "missing",
            "reasons",
            "Members missing from the requested result",
            "Preserve both code and reason",
        ),
    ),
    *_group(
        "conversions",
        "job",
        (
            "verdict",
            "execution.verdict",
            "verdict",
            "Compatibility decision at production",
            "A historical decision grants no new permission",
        ),
        (
            "losses",
            "execution.losses",
            "records",
            "Declared reductions at production",
            "Stage 5 cannot authorize lossy processing",
        ),
        (
            "input_history",
            "upstream_pins",
            "records",
            "Frozen input roles across transfers",
            "In transfer order",
        ),
    ),
    *_group(
        "native",
        "job",
        (
            "producer",
            "execution.producer",
            "name",
            "Actual engine or service",
            "Inspect upstream records for imported results",
        ),
        (
            "builds",
            "execution.builds",
            "versions",
            "Producer build identities",
            "Use version and digest together",
        ),
        (
            "commands",
            "execution.commands",
            "records",
            "Retained operations and arguments",
            "Read-only history",
        ),
        (
            "effective",
            "execution.effective",
            "settings",
            "Effective processing parameters",
            "Native units where reported",
        ),
        (
            "requested",
            "execution.requested",
            "settings",
            "Requested parameters",
            "Compare with effective settings",
        ),
        (
            "artifacts",
            "upstream_outputs",
            "records",
            "Original outputs preserved through receivers",
            "Unresolved files may need relinking",
        ),
    ),
    *_group(
        "native",
        "series",
        (
            "records",
            "assets",
            "references",
            "Original native, metadata and track records",
            "Role, path, SHA-256 and original locator",
        ),
    ),
    *_group(
        "native",
        "model",
        (
            "model",
            "parameters",
            "native and physical",
            "Original model parameters and array IDs",
            "Interpret only a recognized family and revision",
        ),
        (
            "evidence",
            "evidence",
            "asset roles",
            "Evidence supporting a model",
            "Resolve by role within this member",
        ),
    ),
)
BY_KEY = {item.key: item for item in FIELDS}
FAMILY = {
    "motion.grid": "motion",
    "optics.surface": "defocus",
    "alignment.mapping": "alignment",
    "alignment.refinement": "tilt-refinement",
    "alignment.rejections": "track-mask",
    "reconstruction.view_weight": "weight",
}


def search(text: str = "", *, group: str | None = None) -> Catalog:
    """Match all whitespace-separated terms, ignoring case."""
    require(group is None or group in {f.group for f in FIELDS}, "unknown field group")
    terms = text.casefold().split()
    return Catalog(
        fields=tuple(
            f
            for f in FIELDS
            if (group is None or group == f.group)
            and all(t in " ".join(f.model_dump().values()).casefold() for t in terms)
        )
    )


def markdown() -> str:
    lines = [
        "# Scientific field dictionary",
        "",
        "Generated by `wedge metadata fields --markdown`. All fields are read-only. Use a series ID and add a view or model ID for those scopes. Job fields refer to the publication containing that series.",
        "",
    ]
    group = ""
    for index, field in enumerate(FIELDS):
        if group != field.group:
            group = field.group
            lines.extend(
                [
                    f"## {group.upper() if group == 'qc' else group.capitalize()}",
                    "",
                    "| Field | Scope | Meaning | Units | Convention |",
                    "|---|---|---|---|---|",
                ]
            )
        lines.append(
            f"| `{field.key}` | {field.scope} | {field.meaning} | {field.unit} | {field.convention} |"
        )
        if index + 1 == len(FIELDS) or FIELDS[index + 1].group != group:
            lines.append("")
    return "\n".join(lines)
