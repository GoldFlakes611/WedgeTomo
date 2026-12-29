"""Recover the original IMOD patch package from the synthetic arm of a mixed demo."""

import argparse
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from wedgetomo import (
    capacity,
    entry,
    entry_export,
    fit_native,
    fit_plan,
    intake,
    markerless,
    science,
    snapshot,
)
from wedgetomo.geometry import require
from wedgetomo.requests import receipt
from wedgetomo.storage import Record

LEDGER = "intake.json"
LIMIT = 64 * 1024  # room for the generated 32-exposure example ledger
RAW = "raw.mrc"


def evidence(
    root: Path, member: science.Member
) -> tuple[entry.Movies, markerless.Series]:
    """Require the precise synthetic example before describing its preparation."""
    if member.frame is None or member.axis_deg is None or member.fit is None:
        raise ValueError("select the fitted asym patch result")
    require(
        member.stage == "fitted"
        and member.fit.producer == "tiltalign"
        and member.fit.method == "4 by 4 patch tracking"
        and member.frame.xy == (512, 512)
        and member.frame.angpix == 4
        and member.axis_deg == 11
        and member.stack == "stack.mrc"
        and member.applied("unweighted") == ("gain", "motion", "integrate")
        and any(t.model == "Warp motion-corrected sum" for t in member.history),
        "expected the mixed demo's IMOD patch fit to unweighted Warp sums",
    )
    resources = member.resources()
    require(
        {LEDGER, fit_plan.ARCHIVE, "stack.mrc"} <= resources.keys(),
        "expected the original acquisition ledger, fit archive and stack reference",
    )
    item = resources[LEDGER]
    with snapshot.open_asset(root, item) as stream:
        raw = stream.read(intake.MAX_MANIFEST + 1)
    require(
        len(raw) <= intake.MAX_MANIFEST
        and hashlib.sha256(raw).hexdigest() == item.sha256,
        "changed original acquisition ledger",
    )
    request = entry.Request.model_validate_json(raw)
    source = request.source
    if request.series != "asym" or not isinstance(source, entry.Movies):
        raise ValueError("expected the original asym movie ledger")
    cfg = markerless.Series(
        member.frame, member.axis_deg, tuple(v for v in member.views if not v.exclusion)
    )
    cfg.check(markerless.PATCH)
    require(
        source.selected == cfg.ids == member.included
        and len(source.views) == 32
        and len(cfg.ids) == 31
        and [v.id for v in source.views if v.exclusion] == ["retake"],
        "unexpected mixed-demo selection",
    )
    return source, cfg


def save_files(
    archive: ZipFile, stage: Path, sizes: dict[str, int], budget: capacity.ImportBudget
) -> dict[str, str]:
    """Copy only known IMOD filenames and hash each file as it is written."""
    remaining = budget.asset_bytes
    hashes: dict[str, str] = {}
    for name, size in sizes.items():
        h = hashlib.sha256()
        with archive.open(name) as source, (stage / name).open("xb") as out:
            while chunk := source.read(capacity.CHUNK):
                budget.check(stage, remaining)
                out.write(chunk)
                h.update(chunk)
                remaining -= len(chunk)
            require(out.tell() == size, f"incomplete {name}")
            out.flush()
            os.fsync(out.fileno())
        hashes[name] = h.hexdigest()
    budget.check(stage, LIMIT)
    return hashes


def ledger_bytes(
    source: entry.Movies,
    cfg: markerless.Series,
    sha256: str,
    stack: str,
    hashes: dict[str, str],
) -> bytes:
    """Describe exactly the corrected stack and its accompanying native files."""
    acquisition = source.model_dump(
        mode="json",
        include={"xy", "pitch_A", "axis_deg", "sampling_note", "optics", "views"},
    )
    document = dict(
        format="wedge.intake/2",
        series="asym",
        source=dict(
            **acquisition,
            kind="unaligned",
            encoding="mrc2014-f32",
            gain_applied=True,
            state="motion-corrected-unweighted-no-ctf",
            preparation=f"Warp global motion and unweighted sums from job SHA-256 {sha256}",
            file=dict(path=RAW, sha256=stack),
            planes=[dict(view=v.id, sha256=v.plane_sha256) for v in cfg.views],
        ),
        native=dict(
            profile="imod-patch-5.1.12",
            source_sha256=stack,
            views=cfg.ids,
            files=[dict(path=n, sha256=h) for n, h in hashes.items()],
        ),
    )
    return (json.dumps(document, indent=2) + "\n").encode()


@contextmanager
def native_files(
    root: Path, item: science.Resource, cfg: markerless.Series
) -> Iterator[tuple[ZipFile, dict[str, int]]]:
    with snapshot.open_asset(root, item) as stream:
        digest = hashlib.sha256()
        while chunk := stream.read(capacity.CHUNK):
            digest.update(chunk)
        require(digest.hexdigest() == item.sha256, "changed fit archive")
        stream.seek(0)
        with ZipFile(stream) as archive:
            names = (*fit_native.inventory(cfg, markerless.PATCH), fit_native.SECTIONS)
            require(
                sorted(archive.namelist()) == sorted(names)
                and all(n == Path(n).name for n in names),
                "unexpected IMOD package layout",
            )
            # The intermediate prealignment is not part of the reusable fit.
            sizes = {n: archive.getinfo(n).file_size for n in names if n != "pre.mrc"}
            require(
                sizes[RAW] == 1024 + 31 * 512 * 512 * 4
                and sum(sizes.values()) <= snapshot.MAX_DOCS,
                "unexpected size for the example",
            )
            yield archive, sizes


def prepare(
    job: Path, sha256: str, root: Path, output: Path, *, preview: bool
) -> Record:
    data = snapshot.read(job, expected=sha256)
    member = data.members.get("asym")
    if member is None:
        raise ValueError("select a job containing the asym series")
    execution = data.header.provenance.execution
    require(
        execution.operation == markerless.PATCH
        and any(
            b.name == "tiltalign" and b.version == "5.1.12" for b in execution.builds
        ),
        "select the original IMOD 5.1.12 patch job",
    )
    source, cfg = evidence(root, member)
    resources = member.resources()
    item = resources[fit_plan.ARCHIVE]
    require(not os.path.lexists(output), "use a new output directory")
    with ExitStack() as inputs:
        archive, sizes = inputs.enter_context(native_files(root, item, cfg))
        plan = {**sizes, LEDGER: LIMIT}
        budget = capacity.ImportBudget.estimate(LIMIT, plan, list(plan))
        if preview:
            cost = budget.report(output.parent)
            cost["alternative"] = (
                "Inspect the original job directly or choose a larger filesystem."
            )
            return dict(files=sizes, ledger_limit_bytes=LIMIT, storage=cost)
        with entry_export.workspace(
            output,
            receipt([sha256, item.sha256]),
            set(plan),
            required_bytes=budget.peak + budget.reserve_bytes,
        ) as stage:
            hashes = save_files(archive, stage, sizes, budget)
            # Finish the source consistency check before publishing the directory.
            inputs.close()
            stack = hashes.pop(RAW)
            require(stack == resources["stack.mrc"].sha256, "source stack mismatch")
            raw = ledger_bytes(source, cfg, sha256, stack, hashes)
            require(len(raw) <= LIMIT, "example ledger too large")
            with (stage / LEDGER).open("xb") as out:
                out.write(raw)
                out.flush()
                os.fsync(out.fileno())
            result = intake.inspect(stage / LEDGER)
            require(
                result.status == "verified"
                and result.stage == "fitted"
                and result.selected == cfg.ids
                and result.metrics == member.metrics,
                f"fit readback failed {result.issues}",
            )
    return dict(
        ledger=str(output / LEDGER),
        sha256=hashlib.sha256(raw).hexdigest(),
        original=sha256,
        selected=len(cfg.ids),
        bytes=sum(sizes.values()) + len(raw),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="closed asym patch job.wtmd")
    parser.add_argument(
        "--sha256", required=True, help="whole-file digest from the project listing"
    )
    parser.add_argument(
        "--assets", required=True, type=Path, help="restored mixed project"
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new directory for the native package",
    )
    parser.add_argument(
        "--preview", action="store_true", help="estimate storage without creating files"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                prepare(
                    args.job,
                    args.sha256,
                    args.assets,
                    args.output,
                    preview=args.preview,
                ),
                indent=2,
            )
        )
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
