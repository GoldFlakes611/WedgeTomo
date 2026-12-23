"""Project boundary for computed images. Validate pixels before acquiring the write lock."""

import hashlib
from pathlib import Path

from . import catalog, image_steps, intake, snapshot
from . import science as s
from .execution import Execution, Payload, Product
from .geometry import require
from .projections import Writer
from .recipes import Recipe
from .requests import POSTCHECKS, Process, receipt
from .storage import Record, encode


def _seal(c: Recipe, product: Product) -> str:
    data = product.payload
    if not data or not data.execution or len(data.members) != 1:
        raise ValueError("missing validated scientific payload")
    require(
        not (
            data.upstream
            or data.transferred_from
            or data.upstream_pins
            or data.upstream_outputs
            or data.missing
        ),
        "unexpected transfer context",
    )
    return receipt(
        [
            c.model_dump(mode="json"),
            product.kind,
            product.metadata,
            product.hashes,
            snapshot.canonical(data.members[0]),
            snapshot.canonical(data.execution),
            sorted(
                (k, b.spec.id, hashlib.sha256(b.data).hexdigest())
                for k, b in data.blocks.items()
            ),
        ]
    )


def finish(
    ctx: Execution,
    c: Recipe,
    member: s.Member,
    data: snapshot.Snapshot,
    execution: s.Execution,
    files: dict[str, Path],
    details: Record,
) -> Product:
    """Bind exactly the verified files, evidence, block identities and derived metadata."""
    from . import entry_derived

    original = ctx.plan["product"]
    if ctx.gpu is not None:
        from . import cuda_events
        from .storage import digest

        require(
            len(ctx.device_evidence) == len(ctx.plan["commands"]) > 0,
            "unverified GPU operation",
        )
        for index, report in enumerate(ctx.device_evidence, 1):
            name, trace = cuda_events.artifacts(execution.operation, index)
            require(
                report["attempt"] == ctx.attempt
                and report["profile"] == execution.operation
                and report["step"] == index
                and report["board"] == ctx.gpu.board.record()
                and files[name].read_bytes() == (encode(report) + "\n").encode()
                and digest(files[trace]) == report["trace_sha256"],
                "GPU observation or trace changed before publication",
            )
    meta = dict(original["metadata"])
    meta["checks"] = dict.fromkeys(POSTCHECKS, "passed")
    meta["measurements"] = details
    require(meta["ordered_ids"] == list(member.included), "projection order changed")
    output = ctx.directory / "record.json"
    with output.open("x", encoding="utf8") as f:
        f.write(
            encode(
                {
                    "format": catalog.PROFILE,
                    "kind": original["kind"],
                    "metadata": meta,
                    "pins": c.pins,
                    **entry_derived.bind((member,), execution),
                }
            )
            + "\n"
        )
    for role, path in files.items():
        require(
            path == ctx.directory / role and role != "record.json",
            "unexpected image output location",
        )
        item = ctx.seal(role)
        require(ctx.receipts.setdefault(role, item) == item, "staged output changed")
    files = {**files, "record.json": output}
    ctx.append(
        (
            encode(
                {
                    "operation": execution.operation,
                    "pins": c.pins,
                    **entry_derived.bind((member,), execution),
                    "staged": sorted(files),
                }
            )
            + "\n"
        ).encode()
    )
    payload = Payload((member,), dict(data.blocks), execution=execution)
    result = Product(original["kind"], meta, files, payload)
    for a in member.assets:
        if a.path.startswith("staged/"):
            require(
                result.hashes.get(a.role) == a.sha256, "staged pixel checksum changed"
            )
    ctx.validated_output = _seal(c, result)
    return result


def execute(
    ctx: Execution,
    c: Recipe,
    p: Process,
    m: s.Member,
    data: snapshot.Snapshot,
    execution: s.Execution,
) -> Product:
    out = Writer(ctx.directory, ctx.check)
    updated = image_steps.produce(ctx.root, m, p.profile, p.effective, out)
    # Validate the stored headers and pixels, including plane order. A second
    # pass reads the authoritative inputs and compares without a second image file.
    check = Writer(ctx.directory, ctx.check, verify=True)
    expected = image_steps.produce(ctx.root, m, p.profile, p.effective, check)
    require(
        updated == expected and out.files == check.files and out.hashes == check.hashes,
        "image result disagrees with input replay",
    )
    if p.profile == image_steps.INTEGRATE and isinstance(
        m.acquisition, s.MovieAcquisition
    ):
        builds = (*execution.builds, *intake.readers(m.acquisition.encoding))
        execution = replace_execution(execution, builds)
    return finish(
        ctx, c, updated, data, execution, out.files, {"plane_sha256": out.hashes}
    )


def replace_execution(
    execution: s.Execution, builds: tuple[s.Build, ...]
) -> s.Execution:
    return s.Execution.model_validate(
        {
            **execution.model_dump(),
            "builds": builds,
            "environment_sha256": receipt(
                [
                    execution.environment_sha256,
                    [b.model_dump(mode="json") for b in builds],
                ]
            ),
        }
    )


def validate(ctx: Execution, c: Recipe, original: Record, product: Product) -> None:
    ctx.check_receipts()
    require(
        original == ctx.plan["product"] and ctx.validated_output == _seal(c, product),
        "image product or its input plan changed after validation",
    )
