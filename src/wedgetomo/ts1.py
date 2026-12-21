"""Build the reviewed TS_1 measured input from a completed CPU preparation.

This bridge does no image processing. Only the calibrated *inputs* are pinned
here. The fit and the two volumes are calculated by the project jobs.
"""

import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from . import mdoc
from .geometry import require
from .measured import CTF, Acquisition, Asset, Calibration, Series, View
from .measured_audit import audit
from .storage import Record, digest, encode, regular

# The previous ordinary measured import also supplies a qualified, prealigned
# result. Its own transforms, pixels and evidence are audited in full on import.
EXTERNAL = "fffcc940388f1eb31d5d60513b7c553dc91ca596a29f11afa809837e2503af25"
PREPARED = "61b297eb2098a09880ff3a26fb8432ec9c1724050194b307c1509bf5b479dfff"
SERIES_PROFILE = "TS_1 prepared/1"
ALIGNED_PROFILE = "TS_1 global/1"
EXTERNAL_PROFILE = "TS_1 external/1"
READERS = "IMOD 5.1.12 weighted or RELION 5.1.1 double unweighted, CPU, 78 pixels, CTF and dose weighting off"
MDOC = "bff3987f8089877edd1b2b34869bc0f5b0951ce94e236190171dfc2d852ef41d"
GAIN = "d6acc3831c93bd2bf9a7f3c4bb240ff6c18e204f98816e7dd4a1187f042fda5f"
MOVIES = "739ff0a48b23c10be0dd4fef06e6d2690ca7f976a6621dbc1ba13ee91e7dabc1"
STACK = "4758d70e110df3fa5cbc80275c3e8fdb98ffe6131ee4071256322ca5962a39d7"
MOTION = "6c9b610499f03c6b69ebba509cbbf0733ec419729003a9058356a3f28df76d25"
INVENTORY = "72a3930cdfabb4ab1ba95c8ab3f3beb98c86eb1ced2b99718a75eedcbaceecb0"
ALIGNFRAMES = "81549fe1a148d8b9734e9bb65ccc2be382a557efd675a572527a7e5f0f11fe5b"
CHECKS = "a0f95121bb2e09625ad5e68d6485ee9cf9bec1f25ebfbdd29e5b0912c0a6d9eb"
TABLE = "725205e2e155530b192c888737fea7966a50108aa370c29c3e630c3b24c5a751"
PUBLISHED = "858d72a94af98782e2933f7da048d08880893e54c608b2ee938fe2b596c7e572"
OPTICS = "6fdcae79f8785f27287371aab0211e79897c970db0cc3f0eac1aa5cdc2f17637"
SOURCE = "https://doi.org/10.5281/zenodo.11398168"


def profile(series: Series) -> str | None:
    """Qualify a frozen acquisition, including each angle, association and correction.

    Use the typed representation so JSON formatting cannot change a decision.
    No fitted answer is used to qualify a new solution.
    """
    if series.series_id != "TS_1":
        return None
    key = hashlib.sha256(
        (encode(series.model_dump(mode="json")) + "\n").encode()
    ).hexdigest()
    return {PREPARED: SERIES_PROFILE, EXTERNAL: EXTERNAL_PROFILE}.get(key)


def _verify(path: Path, sha: str) -> None:
    require(
        regular(path) and path.resolve() == path and digest(path) == sha,
        f"missing, unsafe or changed TS_1 input {path.name}",
    )


def _copy(folder: Path, name: str, path: Path, sha: str | None = None) -> Asset:
    require(regular(path) and path.resolve() == path, f"unsafe source {path}")
    expected = sha or digest(path)
    target = folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as src, target.open("xb") as out:
        shutil.copyfileobj(src, out)
    _verify(target, expected)
    return Asset(path=name, sha256=expected)


def _write(folder: Path, name: str, data: Record, sha: str | None = None) -> Asset:
    target = folder / name
    with target.open("x", encoding="utf-8") as stream:
        stream.write(encode(data) + "\n")
    expected = sha or digest(target)
    _verify(target, expected)
    return Asset(path=name, sha256=expected)


def _optics(folder: Path, controls: Path) -> tuple[Asset, list[dict[str, str]]]:
    path = controls / "published.csv"
    header = controls / "published.json"
    _verify(path, TABLE)
    _verify(header, PUBLISHED)
    optics = json.loads(header.read_text())["optics"]
    # Do not include the published alignment in the new fit.
    keys = "movie tilt_deg pre_e_A2 defocus_um delta_um astig_deg".split()
    with path.open() as stream:
        rows = [{k: row[k] for k in keys} for row in csv.DictReader(stream)]
    asset = _write(folder, "optics.json", {"optics": optics, "rows": rows}, OPTICS)
    return asset, rows


def _preparation(folder: Path, work: Path) -> tuple[Asset, Record]:
    evidence = work / "fit/frames.json"
    require(
        regular(evidence)
        and evidence.resolve() == evidence
        and evidence.stat().st_size < 65536,
        "invalid frame evidence",
    )
    checks: Record = json.loads(evidence.read_text())
    require(
        isinstance(checks, dict) and "native_stack_sha256" in checks,
        "missing sums identity",
    )
    # IMOD includes a creation timestamp in its native stack. Check that stack
    # locally and retain the deterministic scientific checks as a separate file.
    _verify(work / "corrected/sums.mrc", checks.pop("native_stack_sha256"))
    asset = _write(folder, "frame-checks.json", checks, CHECKS)
    return asset, checks


def _build(folder: Path, raw: Path, work: Path, controls: Path) -> Series:
    rel = "metadata/TS_1.mrc.mdoc"
    sidecar = _copy(folder, "source/" + rel, raw / rel, MDOC)
    gain = _copy(folder, "source/gain/gain_ref.mrc", raw / "gain/gain_ref.mrc", GAIN)
    stack = _copy(folder, "prepared.mrc", work / "fit/raw.mrc", STACK)
    inventory = _copy(folder, "movies.json", work / "input/movies.json", INVENTORY)
    motion = _copy(folder, "motion.txt", work / "corrected/motion.txt", MOTION)
    log = _copy(
        folder, "alignframes.log", work / "corrected/alignframes.log", ALIGNFRAMES
    )
    proof, checks = _preparation(folder, work)
    optics, tables = _optics(folder, controls)
    spec = mdoc.read(folder / sidecar.path)
    require(
        len(spec.movies) == 41
        and {
            p.name
            for p in (raw / "frames").iterdir()
            if p.suffix.lower() in (".tif", ".tiff")
        }
        == {v.filename for v in spec.movies},
        "TS_1 movie inventory differs",
    )
    recipe = _write(
        folder,
        "preparation.json",
        {
            "profile": "wedge.ts1-preparation/1",
            "software": "IMOD 5.1.12 CPU alignframes",
            "frames_per_movie": 3,
            "tiff_rows": "reversed by IMOD",
            "gain_operation": 6,
            "registration_binning": 4,
            "output_binning": 6,
            "mode": 2,
            "pair": -1,
            "memory_GB": 2,
            "binned_xy": [960, 682],
            "binned_angpix": 4.7364,
            "resampling": "Centered low-pass resampling to 10 Å/pixel and per-plane normalization",
            "optics_source": SOURCE,
            "attribution": "Alister Burt (2024), CC BY 4.0. TS_1 optics, pre-exposures and CTF values from the published processing subset. Alignment columns omitted.",
            "source_table_sha256": TABLE,
            "source_summary_sha256": PUBLISHED,
            "ctf_applied": False,
            "dose_weighted": False,
        },
    )
    observations = json.loads((folder / inventory.path).read_text())
    views = []
    for movie, row, native, plane in zip(
        spec.movies, tables, observations, checks["plane_sha256"], strict=True
    ):
        require(
            native["movie"] == row["movie"] == movie.filename
            and native["acquisition"] == movie.acquisition
            and native["z"] == movie.section
            and native["angle_deg"] == movie.nominal_deg
            and native["date"] == movie.acquired_local
            and len(native["frame_counts"]) == movie.frames == 3
            and abs(float(row["tilt_deg"]) - movie.nominal_deg) <= 0.0050001,
            f"TS_1 movie association differs at {movie.id}",
        )
        rel = "frames/" + movie.filename
        asset = _copy(folder, "source/" + rel, raw / rel)
        mean = float(row["defocus_um"]) * 1e4
        half = float(row["delta_um"]) * 5e3
        views.append(
            View(
                id=movie.id,
                section=movie.section,
                acquisition=movie.acquisition,
                movie=asset,
                frames=movie.frames,
                nominal_deg=movie.nominal_deg,
                effective_deg=movie.nominal_deg,
                pre_exposure_e_A2=float(row["pre_e_A2"]),
                dose_evidence=optics,
                ctf=CTF(
                    defocus_u_A=mean + half,
                    defocus_v_A=mean - half,
                    astigmatism_deg=float(row["astig_deg"]) % 180,
                    evidence=optics,
                ),
                exclusion=None,
                plane_sha256=plane,
                transform=None,
            )
        )
    identities = "".join(
        v.movie.sha256 for v in sorted(views, key=lambda v: v.movie.path)
    )
    require(
        hashlib.sha256(identities.encode()).hexdigest() == MOVIES, "changed TS_1 movies"
    )
    return Series(
        profile="wedge.measured/1",
        series_id=spec.series_id,
        acquisition=Acquisition(
            detector_xy=spec.detector_xy,
            voltage_kv=spec.voltage_kv,
            nominal_axis_deg=spec.nominal_axis_deg,
            metadata=sidecar,
            sampling=Calibration(
                angpix=spec.angpix,
                origin="measured",
                evidence=sidecar,
                prior_angpix=None,
                reason=None,
            ),
        ),
        coordinates="right-handed-xyz-centered",
        defocus_hand=None,
        physical_hand=None,
        binning=6,
        binned_angpix=4.7364,
        sampling=Calibration(
            angpix=10,
            origin="derived",
            evidence=recipe,
            prior_angpix=None,
            reason="Centered low-pass resampling from 4.7364 Å to 10 Å and per-plane normalization",
        ),
        prepared_xy=(454, 324),
        stack_xy=(454, 324),
        stack=stack,
        gain=gain,
        motion=motion,
        applied=("gain", "motion", "resample"),
        dose_weighted=False,
        ctf_corrected=False,
        fit=None,
        views=tuple(views),
        volumes=(),
        provenance=(inventory, log, proof, recipe, optics),
    )


def prepare(raw: Path, work: Path, controls: Path, destination: Path) -> Record:
    """Publish one complete, portable measured bundle at a previously unused location."""
    roots = tuple(p.resolve(strict=True) for p in (raw, work, controls))
    parent = destination.parent.resolve(strict=True)
    target = parent / destination.name
    require(
        target.name not in ("", ".", "..")
        and not target.exists()
        and not target.is_symlink(),
        "choose a new preparation directory",
    )
    require(
        not any(target.is_relative_to(src) for src in roots),
        "keep prepared files outside input trees",
    )
    with tempfile.TemporaryDirectory(prefix=".wedge-series-", dir=parent) as temporary:
        folder = Path(temporary) / "series"
        folder.mkdir()
        series = _build(folder, *roots)
        require(
            profile(series) == SERIES_PROFILE,
            "TS_1 preparation differs from the qualified scientific record",
        )
        checked = audit(series, folder)
        manifest = _write(folder, "series.json", series.model_dump(mode="json"))
        require(
            not target.exists() and not target.is_symlink(),
            "preparation destination appeared",
        )
        folder.rename(target)
    return {
        "source_profile": series.profile,
        "series": series.series_id,
        "manifest": str(target / manifest.path),
        "sha256": manifest.sha256,
        "assets": checked,
        "views": len(series.views),
        "applied": list(series.applied),
    }
