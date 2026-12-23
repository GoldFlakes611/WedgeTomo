"""Self-consistency of the direct CPU records emitted by the legacy adapters."""

import hashlib
from collections.abc import Sequence

from . import __version__, bundle, readers
from . import science as s
from .geometry import require


def _digest(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


def _original(file: s.Resource) -> str:
    return file.origin.path if file.origin else file.path


def _p1(
    op: str, member: s.Member, series: bundle.Bundle, outputs: dict[str, s.Resource]
) -> tuple[s.Command, ...]:
    from . import alignment

    fitted = {v.id: v.transform.rigid.shift_px for v in member.views if v.transform}
    files = member.resources()
    rows = series.selected()
    hashes = alignment._controls(series)
    hashes["canonical.xf"] = alignment._canonical([fitted[v.id] for v in rows])
    for role, body in hashes.items():
        acceptable = {_digest(body)}
        if role == "fit.in":
            acceptable.add(_digest(alignment._PRIOR_FIT))
        require(
            role in files and files[role].sha256 in acceptable,
            f"P1 {role} control disagreement",
        )
    if op == "align":
        require(
            not member.volume
            and set(outputs)
            == {
                "selected.mrc",
                "tracks.fid",
                "aligned.mrc",
                *alignment.FIT_FILES,
                *hashes,
            },
            "wrong alignment products",
        )
        return tuple(
            s.Command(
                program=cmd[0],
                arguments=tuple(cmd[1:]),
                stdin="fit.in" if cmd[0] == "tiltalign" else None,
            )
            for cmd in alignment.COMMANDS
        )
    volume = member.volume
    require(
        volume
        and volume.asset == "volume.mrc"
        and volume.producer == s.LEGACY_PRODUCERS[op]
        and volume.landmarks_A
        and member.included == member.aligned_ids
        and volume.parents == (files["aligned.mrc"].sha256,),
        "inconsistent direct P1 volume",
    )
    args, controls = readers.controls(op, [v.row() for v in rows])
    expected = {"volume.mrc", *controls}
    if op == "relion":
        expected.update(f"{v.id}.mrc" for v in rows)
    require(set(outputs) == expected, "wrong reconstruction products")
    for role, body in controls.items():
        require(
            outputs[role].sha256 == _digest(body),
            f"P1 reconstruction {role} control disagreement",
        )
    return (
        s.Command(
            program=args[0],
            arguments=tuple(args[1:]),
            stdin="tilt.in" if op == "imod" else None,
        ),
    )


def _measured(op: str, member: s.Member) -> tuple[s.Command, ...]:
    from . import measured_alignment, measured_readers

    steps = {
        "measured-align": measured_alignment.STEPS,
        "measured-imod": measured_readers.IMOD,
        "measured-relion": measured_readers.RELION,
    }[op]
    require(
        member.acquisition
        and member.acquisition.profile == "wedge.measured/1"
        and member.aligned
        and member.fit
        and len(member.included) == 41
        and ((op == "measured-align") == (member.volume is None)),
        "inconsistent measured CPU products",
    )
    if member.volume:
        require(
            member.volume.shape_xyz == (348, 474, 78)
            and member.volume.asset == "volume.mrc"
            and member.volume.producer
            == ("IMOD 5.1.12" if op == "measured-imod" else "RELION 5.1.1 double"),
            "inconsistent measured CPU volume",
        )
    return tuple(
        s.Command(
            program=step.argv[0], arguments=tuple(step.argv[1:]), stdin=step.stdin
        )
        for step in steps
    )


def _values(group: Sequence[s.Setting]) -> dict[str, object]:
    require(all(t.unit is None for t in group), "unexpected legacy parameter units")
    return {t.name: t.value for t in group}


def check(
    provenance: s.Provenance,
    count: int,
    member: s.Member,
    series: bundle.Bundle | None,
) -> None:
    """Rebuild the exact operation at the source, independently of any transfers."""
    execution = (*provenance.upstream, provenance.execution)[0]
    op = execution.operation
    if op not in s.LEGACY_PRODUCERS or execution.adapter not in {
        "wedgetomo/0.3.0",
        f"wedgetomo/{__version__}",
    }:
        return
    from . import jobs, recipes

    pins = (*provenance.upstream_pins, provenance.pins)[0]
    outputs = (*provenance.upstream_outputs, provenance.outputs)[0]
    source = (*provenance.transferred_from, provenance.source)[0]
    alignment = op in ("align", "measured-align")
    require(
        count == 1
        and not provenance.missing
        and len(pins) == 1
        and pins[0].role == ("series" if alignment else "alignment")
        and execution.verdict == "fully-supported",
        "missing or inconsistent CPU input or verdict",
    )
    files = member.resources()
    by_role = {f.role: f for f in outputs}
    for f in outputs:
        require(
            _original(f) == f"objects/{source.revision}/{f.role}"
            and f.branch == "unknown"
            and f.size is not None,
            "incorrect direct output locator or branch",
        )
        # A reconstruction may also produce a native control with the same
        # role as one kept from its alignment, e.g. angles.tlt.
        if f.role in files and (alignment or f.role in ("volume.mrc", "tilt.in")):
            item = files[f.role]
            require(
                item.path == f.path
                and item.sha256 == f.sha256
                and item.size == f.size
                and _original(item) == _original(f),
                "CPU output and member evidence disagree",
            )
    require(
        ("aligned.mrc" if alignment else "volume.mrc") in by_role,
        "missing CPU product",
    )
    if op in recipes.MEASURED:
        profile = recipes.SETTINGS[op]
        expected = profile.model_validate(_values(execution.requested)).model_dump()
        actual = profile.model_validate(_values(execution.effective)).model_dump()
        commands = _measured(op, member)
    else:
        if series is None:
            raise ValueError("direct P1 operation lacks calibration")
        parent = "raw.mrc" if alignment else "aligned.mrc"
        require(
            _original(files[parent]) == f"objects/{pins[0].revision}/{parent}",
            "wrong P1 source pin",
        )
        parameters = jobs.PARAMETERS[op]
        expected = parameters.model_validate(_values(execution.requested)).model_dump()
        actual = parameters.model_validate(_values(execution.effective)).model_dump()
        commands = _p1(op, member, series, by_role)
    resources = _values(execution.resources)
    require(
        actual == expected == _values(execution.effective)
        and resources == recipes.Resources.model_validate(resources).model_dump(),
        "CPU settings disagree with resolved parameters",
    )
    programs = {c.program for c in commands}
    require(
        commands == execution.commands
        and {b.name for b in execution.builds} == {"wedgetomo", *programs}
        and all(
            b.sha256 and b.launcher_sha256
            for b in execution.builds
            if b.name in programs
        ),
        "CPU producer, build or arguments disagree with control",
    )
