"""Real binaries only. Use WEDGE_INTEGRATION=1 or WEDGE_INTEGRATION=imod."""

import json
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from unittest.mock import patch

import mrcfile
import numpy as np
import pytest

from wedgetomo import (
    alignment,
    jobs,
    metadata,
    native,
    runner,
    science,
    series,
    storage,
)
from wedgetomo.alignment import Solution
from wedgetomo.comparison import compare
from wedgetomo.execution import Execution
from wedgetomo.geometry import read_mrc

PROFILE = os.environ.get("WEDGE_INTEGRATION")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        PROFILE not in ("imod", "1"), reason="set WEDGE_INTEGRATION=imod or 1"
    ),
]
both = pytest.mark.skipif(
    PROFILE != "1", reason="two real backends require WEDGE_INTEGRATION=1"
)


def job(root, kind, rid):
    return jobs.create(root, jobs.Config(kind=kind, input=rid))["job"]


def ok(root, j):
    outcome = runner.run(root, j)
    assert outcome["state"] == "succeeded", (
        f"job {j}, attempt {outcome['attempt']}: {outcome['detail']}"
    )
    return outcome["revision"]


@pytest.fixture
def aligned(project, prepared):
    return ok(project, job(project, "align", prepared))


def test_direct_alignment_and_separate_tilt(project, prepared, aligned):
    a = series.describe(project, aligned)
    assert a["parent"] == prepared
    assert len(a["metadata"]["transforms"]) == 31
    assert a["metadata"]["max_translation_error_px"] <= 0.2
    assert a["metadata"]["max_density_error"] <= 0.004
    assert all(f["status"] == "available" for f in a["artifacts"])
    work = project / "objects" / aligned
    xf = np.loadtxt(work / "canonical.xf")
    np.testing.assert_allclose(xf[16], (1, 0, 0, 1, -3, -2), atol=0.002)
    assert (work / "fit.resid").read_text().split()[0] == "248"
    assert (work / "fit.in").read_text().splitlines().count("CrossValidate 0") == 1
    assert "points left out" not in jobs.logs(project, 1)["log"]
    j = job(project, "imod", aligned)
    # Remove all dependency on mutable staging.
    shutil.rmtree(project / "runs")
    (project / "runs").mkdir()
    result = json.loads(
        subprocess.check_output(["wedge", "job", "run", project, str(j)])
    )
    volume = series.describe(project, result["revision"])
    assert volume["parent"] == aligned
    assert volume["metadata"]["measurements"]["max_distance_A"] <= 20
    assert volume["metadata"]["native_axes"] == ["x", "-z", "y"]
    assert "Reconstruction of 160 slices complete." in jobs.logs(project, j)["log"]
    with pytest.raises(ValueError):
        jobs.change(project, j, prepared)
    with pytest.raises(ValueError):
        jobs.Config(kind="align", parameters={"binning": 2})


def test_unexpected_cross_validation(project, aligned):
    """Even a real successful leave-out run is outside this single-fit profile."""
    before = series.revisions(project)
    requested = alignment.FIT.replace("CrossValidate 0", "CrossValidate 1")
    with patch.object(alignment, "FIT", requested):
        result = runner.run(project, 1)
    assert result["state"] == "failed" and "cross-validation" in result["detail"], (
        result
    )
    report = jobs.logs(project, 1)["log"]
    assert "searches with points left out" in report
    assert "Global leave-out error" in report
    assert series.revisions(project) == before
    assert runner.run(project, 1, retry=True)["state"] == "succeeded"


def test_alignment_corruptions_project_and_output(project, prepared, aligned):
    source = series.describe(project, aligned)
    with storage.transaction(project) as db:
        b = series.load(db, prepared)
        stack = read_mrc(
            storage.verified(project, db, aligned, "aligned.mrc"),
            (31, 160, 160),
            native="aligned",
        )
    solution = Solution.model_validate_json(json.dumps(source["metadata"]))
    t = solution.transforms
    for change in [
        {"history": (*solution.history, "global_translation")},
        {"transforms": t[::-1]},
        {"transforms": t[:-1]},
        {"pixel_A": 20},
        {"axis_deg": 1},
        {
            "transforms": (
                t[0],
                t[1].model_copy(update={"dx_px": 2 * t[1].dx_px}),
                *t[2:],
            )
        },
    ]:
        with pytest.raises(ValueError):
            solution.model_copy(update=change).verify(b, prepared, stack)
    original = Execution.run
    for mode in ("truncated", "local", "doubled", "old", "unexpected"):

        def inject(ctx, stdin=None, case=mode):
            log = original(ctx, stdin)
            d = ctx.directory
            if ctx.index == 2:
                if case == "truncated":
                    p = d / "fit.tlt"
                    p.write_text("\n".join(p.read_text().splitlines()[:-1]))
                if case == "local":
                    p = d / "fit.xtilt"
                    p.write_text(p.read_text().replace("0.00", "0.01", 1))
                if case == "doubled":
                    x = np.loadtxt(d / "fit.xf")
                    x[:, 4:] *= 2
                    np.savetxt(d / "fit.xf", x)
            if ctx.index == 3:
                if case == "old":
                    shutil.copyfile(
                        project / "objects" / aligned / "aligned.mrc", d / "aligned.mrc"
                    )
                if case == "unexpected":
                    (d / "local.xf").touch()
            return log

        with patch.object(Execution, "run", inject):
            assert runner.run(project, 1)["state"] == "failed"
    assert len(series.revisions(project)) == 2
    assert series.describe(project, aligned) == source


def test_imod_reader_negative(project, aligned):
    j = job(project, "imod", aligned)
    rid = ok(project, j)
    before = series.revisions(project)
    original = Execution.run
    for mode in ("stale", "sign", "reversed_file", "damaged"):

        def inject(ctx, stdin=None, case=mode):
            log = original(ctx, stdin)
            d = ctx.directory
            path = d / "volume.mrc"
            if case == "stale":
                shutil.copyfile(project / "objects" / rid / "volume.mrc", path)
            elif case == "reversed_file":
                p = d / "angles.tlt"
                p.write_text("\n".join(p.read_text().splitlines()[::-1]))
            else:
                with mrcfile.open(path, mode="r+") as f:
                    if case == "sign":
                        f.data[:] = f.data[:, ::-1, :].copy()
                    else:
                        f.header.origin.x = 1
            return log

        with patch.object(Execution, "run", inject):
            assert runner.run(project, j)["state"] == "failed"
    assert series.revisions(project) == before
    (project / "objects" / aligned / "fit.tlt").unlink()
    with pytest.raises(ValueError, match="missing"):
        runner.run(project, j)
    assert series.revisions(project) == before


@both
def test_pair_and_lineage(project, aligned):
    a = ok(project, job(project, "imod", aligned))
    b = ok(project, job(project, "relion", aligned))
    report = compare(project, a, b)
    assert report["alignment"] == aligned and report["pair"]["max_distance_A"] <= 20
    assert len(report["ordered_ids"]) == 31
    assert report["relion"]["signal"]["max_abs_error"] <= 2e-5
    assert report["imod"]["signal"]["max_abs_error"] <= 0.004
    fit = metadata.inspect(project, aligned)
    assert fit["header"]["provenance"]["execution"]["commands"][1]["stdin"] == "fit.in"
    swapped = fit["members"]["P1"]
    order = swapped["projection_ids"]
    order[1], order[2] = order[2], order[1]
    with pytest.raises(ValueError, match="P1 translation controls"):
        science.Member.model_validate_json(json.dumps(swapped))
    for engine, rid in (("imod", a), ("relion", b)):
        assert report[engine]["signal"]["samples"] == 1638400
        value = metadata.inspect(project, rid)
        member = value["members"]["P1"]
        metrics = {m["name"]: m for m in member["metrics"]}
        assert (
            metrics["max_distance_A"]["count"] == metrics["min_contrast"]["count"] == 12
        )
        assert metrics["max_abs_error"]["count"] == 1638400
        assert (
            metrics["max_abs_error"]["value"]
            == report[engine]["signal"]["max_abs_error"]
        )
        assert metrics["max_distance_A"]["value"] == report[engine]["max_distance_A"]
        assert metrics["min_contrast"]["value"] == report[engine]["min_contrast"]
        assert member["volume"]["landmarks_A"] == report[engine]["positions_A"]
        assert len(member["p1_reference_A"]) == 12
        for edit in (
            "axis",
            "landmark",
            "missing",
            "turn",
            "count",
            "direction",
            "origin",
            "pitch",
            "fit",
            "worst",
            "index",
            "dose",
            "parameters",
            "branch",
            "weighted",
            "algorithm",
            "filter",
        ):
            copy = json.loads(json.dumps(member))
            by_name = {x["name"]: x for x in copy["metrics"]}
            first = copy["views"][0]
            if edit == "axis":
                by_name["max_x_A"]["value"] = 60.0
            if edit == "landmark":
                copy["volume"]["landmarks_A"][0][1] += 1.0
            if edit == "turn":
                first["transform"]["rigid"]["matrix"] = [0.0, -1.0, 1.0, 0.0]
            if edit == "missing":
                first.update(transform=None, transform_state="absent")
            if edit == "count":
                by_name["max_y_A"]["count"] = 1
            if edit == "direction":
                copy["volume"]["axes_crs"][0] = -1
            if edit == "origin":
                copy["volume"]["origin_A"][0] += 10.0
            if edit == "pitch":
                copy["volume"]["voxel_A"][0] = 5.0
            if edit == "fit":
                copy["fit"]["axis_deg"] = 90.0
            if edit == "worst":
                by_name["max_z_A"]["worst"] = [12]
            if edit == "index":
                by_name["max_spot_error_px"]["worst"][1] = 100000
            if edit == "dose":
                copy["history"].append(
                    {
                        "operation": "dose",
                        "branch": "volume",
                        "state": "applied",
                        "model": "test",
                    }
                )
            if edit == "parameters":
                if engine == "imod":
                    copy["history"][-1]["settings"][0]["value"] = 0.12
                else:
                    copy["history"][-1]["model"] = "unspecified"
            if edit == "branch":
                copy["volume"]["weighting"] = "different"
            if edit == "weighted":
                next(a for a in copy["assets"] if a["role"] == "aligned.mrc")[
                    "branch"
                ] = "weighted"
            if edit == "algorithm":
                copy["volume"]["algorithm"] = "SIRT"
            if edit == "filter":
                copy["volume"]["filter"] = None
            with pytest.raises(ValueError):
                science.Member.model_validate_json(json.dumps(copy))
        with storage.transaction(project, reading=True) as db:
            loaded = metadata.load(db, rid)
        from wedgetomo.snapshot import Snapshot

        for change in (
            "input",
            "output",
            "flags",
            "program",
            "build",
            "threads",
            "weighted",
            "kind",
            "version",
            "launcher",
        ):
            data = loaded.header.provenance.model_dump()
            declaration = data["execution"]
            if change == "input":
                data["pins"] = ()
            if change in ("output", "weighted"):
                out = next(r for r in data["outputs"] if r["role"] == "volume.mrc")
                if change == "output":
                    out["path"] = "objects/" + rid + "/other.mrc"
                else:
                    out["branch"] = "weighted"
            if change == "kind":
                next(f for f in data["outputs"] if f["role"] == "volume.mrc")[
                    "kind"
                ] = "movie"
            if change == "version":
                next(
                    f
                    for f in declaration["builds"]
                    if f["name"] == declaration["producer"]
                )["version"] = "4.9.1"
            if change == "launcher":
                if engine != "relion":
                    continue
                next(
                    f
                    for f in declaration["builds"]
                    if f["name"] == declaration["producer"]
                )["launcher_sha256"] = "0" * 64
            if change == "flags":
                next(k for k in declaration["effective"] if k["name"] == "ctf")[
                    "value"
                ] = True
            if change == "program":
                declaration["commands"][0]["arguments"] = ()
            if change == "build":
                next(
                    b
                    for b in declaration["builds"]
                    if b["name"] == declaration["producer"]
                )["sha256"] = None
            if change == "threads":
                next(k for k in declaration["resources"] if k["name"] == "threads")[
                    "value"
                ] = 20
            with pytest.raises(ValueError):
                Snapshot.freeze(
                    science.Provenance.model_validate(data),
                    tuple(loaded.members.values()),
                    loaded.blocks,
                )
        original = value["header"]["provenance"]["execution"]
        assert original["producer"] == member["volume"]["producer"]
        for key, val in (
            ("producer", "wedgetomo"),
            ("commands", []),
            ("wrappers", ["unknown"]),
        ):
            with pytest.raises(ValueError, match="native execution"):
                science.Execution.model_validate_json(
                    json.dumps({**original, key: val})
                )
        changed = json.loads(json.dumps(member))
        changed["views"][0]["transform"]["rigid"]["shift_px"][0] += 0.01
        with pytest.raises(ValueError, match="translation error"):
            science.Member.model_validate_json(json.dumps(changed)).check_blocks(
                loaded.blocks
            )
        if engine == "imod":
            assert (
                value["header"]["provenance"]["execution"]["commands"][0]["stdin"]
                == "tilt.in"
            )
            assert member["volume"]["filter"] == "RADIAL .35 .035, FalloffIsTrueSigma 1"
            assert member["history"][-1]["evidence"] == "tilt.in"
        else:
            assert member["volume"]["weighting"] == "unweighted"
    assert len(jobs.status(project, 1)["attempts"]) == 1
    other = ok(project, 1)
    again = ok(project, job(project, "imod", other))
    with pytest.raises(ValueError, match="distinct alignment"):
        compare(project, again, b)
    with pytest.raises(ValueError):
        compare(project, a, a)
    assert compare(project, a, b) == report
    v = project / "objects" / b / "volume.mrc"
    with mrcfile.open(v, mode="r+") as f:
        f.data[2, 4, 6] += 0.005
    with pytest.raises(ValueError, match="changed native"):
        compare(project, a, b)


@both
def test_relion_negative(project, aligned):
    j = job(project, "relion", aligned)
    rid = ok(project, j)
    before = series.revisions(project)
    original = Execution.run
    with pytest.raises(ValueError):
        jobs.Config(kind="relion", parameters={"ctf": True})
    for mode in (
        "stale",
        "sign",
        "legacy",
        "scale",
        "same_peaks",
        "order",
        "wrong_dose",
    ):

        def inject(ctx, stdin=None, case=mode):
            log = original(ctx, stdin)
            d = ctx.directory
            path = d / "tomograms/rec_P1.mrc"
            star = d / "views.star"
            if case == "stale":
                shutil.copyfile(project / "objects" / rid / "volume.mrc", path)
            elif case == "legacy":
                star.write_text(
                    star.read_text().replace("loop_", "loop_\n_rlnTomoProjX")
                )
            elif case == "order":
                shutil.copyfile(d / "e03.mrc", d / "e01.mrc")
            elif case == "wrong_dose":
                star.write_text(star.read_text().replace("43.5", "44.5", 1))
            else:
                with mrcfile.open(path, mode="r+") as f:
                    if case == "sign":
                        f.data[:] = f.data[::-1].copy()
                    elif case == "scale":
                        f.voxel_size = 9
                    else:
                        f.data[8, 5, 67] += 0.02
                        f.update_header_stats()
            return log

        with patch.object(Execution, "run", inject):
            result = runner.run(project, j)
            assert result["state"] == "failed", (mode, result)
            if mode == "same_peaks":
                assert "signal discrepancy" in result["detail"]
    assert series.revisions(project) == before


def test_native_calibration_before_receipt(project, aligned):
    import struct

    from wedgetomo.alignment import model

    for name, count in [("tracks.fid", 31), ("fit.3dmod", 1)]:
        data = (project / "objects" / aligned / name).read_bytes()
        bad = project / "reader-test"
        for offset in (172, 184, 216, 228, -40, -12):
            altered = bytearray(data)
            struct.pack_into(">f", altered, offset, 22.0)
            bad.write_bytes(altered)
            with pytest.raises(ValueError, match="calibration"):
                model(bad, count)
    original = Execution.seal
    for old, new in [
        ("10.00000", "20.00000"),
        ("160", "320"),
        ("Pix:", ""),
        ("Dim:", "extra Dim:"),
    ]:

        def corrupt(ctx, name, before=old, after=new):
            if name == "fit.xyz" and name not in ctx.receipts:
                p = ctx.directory / name
                p.write_text(p.read_text().replace(before, after, 1))
            return original(ctx, name)

        with patch.object(Execution, "seal", corrupt):
            result = runner.run(project, 1)
        assert result["state"] == "failed" and "XYZ" in result["detail"]
        assert len(series.revisions(project)) == 2


def test_native_flags_before_seal(project, aligned):
    j = job(project, "imod", aligned)
    original = Execution.seal
    before = series.revisions(project)
    for target, legacy in [
        ("aligned.mrc", False),
        ("volume.mrc", False),
        ("volume.mrc", True),
    ]:

        def corrupt(ctx, name, role=target, legacy_origin=legacy):
            if name == role and name not in ctx.receipts:
                p = ctx.directory / name
                data = bytearray(p.read_bytes())
                if legacy_origin:
                    data[156] &= ~4
                    data[108:112] = bytes(4)
                else:
                    data[156] |= 32
                p.write_bytes(data)
            return original(ctx, name)

        with patch.object(Execution, "seal", corrupt):
            result = runner.run(project, 1 if target == "aligned.mrc" else j)
        assert result["state"] == "failed" and "flags" in result["detail"]
        assert series.revisions(project) == before


def test_residual_vectors_before_seal(project, aligned):
    original = Execution.seal
    run = Execution.run
    for case in ("all", "one", "sd", "mean", "format"):

        def replace(ctx, name, mode=case):
            if name == "fit.resid" and name not in ctx.receipts:
                path = ctx.directory / name
                rows = path.read_text().splitlines()
                for i in range(1, len(rows)) if mode == "all" else [214]:
                    if mode == "format":
                        rows[i] = rows[i][:-7] + "0.00200"
                    elif mode in ("all", "one"):
                        rows[i] = rows[i][:-15] + f"{0.15:7.2f} {0.04:7.2f}"
                path.write_text("\n".join(rows) + "\n")
            return original(ctx, name)

        def log(ctx, stdin=None, mode=case):
            result = run(ctx, stdin)
            if ctx.index == 2 and mode in ("mean", "sd"):
                return result.replace(
                    "0.0000   0.000 nm",
                    "0.0030   0.000 nm" if mode == "mean" else "0.0000   0.004 nm",
                )
            return result

        with (
            patch.object(Execution, "seal", replace),
            patch.object(Execution, "run", log),
        ):
            bad = runner.run(project, 1)
        assert bad["state"] == "failed" and "residual" in bad["detail"], (case, bad)
        assert len(series.revisions(project)) == 2


@both
def test_relion_margin_before_receipt(project, aligned):
    original = Execution.seal
    j = job(project, "relion", aligned)

    def corrupt(ctx, name):
        if name == "tomograms/rec_P1.mrc" and name not in ctx.receipts:
            with mrcfile.open(ctx.directory / name, mode="r+") as f:
                f.data[12, 11, 0] += 0.004
                f.update_header_stats()
        return original(ctx, name)

    with patch.object(Execution, "seal", corrupt):
        result = runner.run(project, j)
    assert result["state"] == "failed" and "signal discrepancy" in result["detail"]
    assert len(series.revisions(project)) == 2


def test_tilt_density_before_receipt(project, aligned):
    original = Execution.seal
    j = job(project, "imod", aligned)

    def replace(ctx, name):
        if name == "volume.mrc" and name not in ctx.receipts:
            with mrcfile.open(ctx.directory / name, mode="r+") as f:
                f.data[4, 10, 151] += 0.02
                f.update_header_stats()
        return original(ctx, name)

    with patch.object(Execution, "seal", replace):
        result = runner.run(project, j)
    assert result["state"] == "failed" and "signal discrepancy" in result["detail"]
    assert len(series.revisions(project)) == 2


@pytest.mark.parametrize("mode", ["edge", "statistics", "model"])
def test_coordinated_changes_before_receipt(project, aligned, mode):
    import struct

    original = Execution.seal

    def inject(ctx, name):
        path = ctx.directory / name
        if name not in ctx.receipts:
            if mode == "model" and name == "fit.3dmod":
                body = bytearray(path.read_bytes())
                for i, dx in enumerate([0.1, -0.1]):
                    offset = 440 + i * 32
                    struct.pack_into(
                        ">f",
                        body,
                        offset,
                        struct.unpack_from(">f", body, offset)[0] + dx,
                    )
                path.write_bytes(body)
            elif mode == "model" and name == "fit.xyz":
                path.write_text(
                    path.read_text()
                    .replace("27.80", "27.90", 1)
                    .replace("104.80", "104.70", 1)
                )
            elif mode != "model" and name == "aligned.mrc":
                with mrcfile.open(path, mode="r+") as f:
                    if mode == "edge":
                        f.data[10, 0, 50] += 0.02
                        f.update_header_stats()
                    else:
                        f.header.dmean = 3.0
        return original(ctx, name)

    with patch.object(Execution, "seal", inject):
        result = runner.run(project, 1)
    assert result["state"] == "failed", result
    assert len(series.revisions(project)) == 2


@both
def test_old_relion_timestamp(project, aligned):
    original = Execution.seal
    j = job(project, "relion", aligned)

    def replace(ctx, name):
        if name == "tomograms/rec_P1.mrc" and name not in ctx.receipts:
            with mrcfile.open(ctx.directory / name, mode="r+") as f:
                f.header.label[0] = b"Relion    11-Jun-04  22:11:00"
        return original(ctx, name)

    with patch.object(Execution, "seal", replace):
        result = runner.run(project, j)
    assert result["state"] == "failed" and "timestamp" in result["detail"]
    assert len(series.revisions(project)) == 2


@contextmanager
def changed_output(old, new):
    """Alter one complete child report before the adapter parses or seals it."""
    original = Execution.run
    hits = []

    def inject(ctx, stdin=None):
        start = len(ctx.captured)
        text = original(ctx, stdin)
        data = text.encode()
        if isinstance(old, re.Pattern):
            altered, matches = old.subn(new, data, count=1)
        else:
            matches = old in data
            altered = data.replace(old, new, 1)
        if not matches:
            return text
        # A native line can span arbitrary reads. Change only the payload,
        # keeping its command and receipt intact and both log copies identical.
        section = ctx.captured[start:]
        assert section.count(data) == 1 and altered != data
        ctx.captured[start:] = section.replace(data, altered, 1)
        (ctx.directory / "run.log").write_bytes(ctx.captured)
        ctx.check_log()
        hits.append(ctx.index)
        return altered.decode()

    with patch.object(Execution, "run", inject):
        yield hits
    assert len(hits) == 1, (old, hits)


def reject_logged_change(project, number, old, new):
    before = series.revisions(project)
    with changed_output(old, new) as hits:
        result = runner.run(project, number)
        assert hits, (result["detail"], old)
    assert result["state"] == "failed", result
    assert series.revisions(project) == before
    assert new.decode() in jobs.logs(project, number)["log"]


def test_split_native_line(project, aligned):
    pread = os.pread
    observed = []

    def split(fd, size, offset):
        block = pread(fd, min(size, 8), offset)
        observed.append(len(block))
        return block

    with patch("os.pread", split):
        reject_logged_change(project, 1, b"FORMATTED", b"UNFORMATTED")
    assert 0 < max(observed) < len(b"FORMATTED")


def test_imod_contradictory_log(project, aligned):
    lines = jobs.logs(project, 1)["log"].encode().splitlines()
    view = next(s for s in lines if s.split()[:3] == [b"1", b"0.0", b"-60.0"])
    bead = next(s for s in lines if s.split()[:3] == [b"1", b"-52.50", b"-66.50"])
    origin = next(s for s in lines if b"Origin on x,y,z" in s)
    first_outlier = next(
        s for s in lines if s.split()[:5] == [b"1", b"1", b"1", b"41.19", b"13.50"]
    )
    transform = re.compile(rb"FORMATTED +ro +file opened: [^\r\n]*canonical\.xf")
    for old, new in [
        (b"8 contours, 248 points", b"8 contours, 248 points and another model"),
        (
            b"At minimum tilt, rotation angle is    0.00",
            b"At minimum tilt, rotation angle is    1.00",
        ),
        (transform, b"FORMATTED  ro  file opened: second.xf"),
        (transform, b"FORMATTED  ro  file opened: /other/canonical.xf"),
        (view, view.rsplit(None, 1)[0] + b" 0.15"),
        (bead, bead.rsplit(None, 1)[0] + b" 0.1500"),
        (bead, bead.rsplit(None, 1)[0] + b" 0.0003"),
        (first_outlier, first_outlier.rsplit(None, 1)[0] + b" 14.99"),
        (first_outlier, first_outlier.rsplit(None, 1)[0] + b" 13.00"),
        (first_outlier, first_outlier.rsplit(None, 1)[0] + b" 12.00"),
        (first_outlier, first_outlier.rsplit(None, 1)[0] + b" 11.40"),
        (first_outlier, first_outlier.rsplit(None, 1)[0] + b" 3.05"),
        (view, view + b"\n" + view.replace(b"-60.0", b"-59.0")),
        (b"Opened OLD file: angles.tlt", b"Opened OLD file: old.tlt"),
        (b"Variable mappings", b"Beam tilt angle = 1.5\nVariable mappings"),
        (b"496/  81 =   6.12", b"496/  82 =   6.05"),
        (re.compile(rb"Final +F : +\d+\.\d{6}"), b"Final   F :        0.100000"),
        (re.compile(rb"Final +F : +\d+\.\d{6}"), b"Final   F :        0.000001"),
        (b"SURFACE ANALYSIS:", b"Opened OLD file: test.xf\nSURFACE ANALYSIS:"),
        (b"1 : selected.mrc", b"1 : previous.mrc"),
        (origin, origin.rsplit(None, 1)[0] + b" 10.000"),
        (b"90.000   90.000   90.000", b"90.000   91.000   90.000"),
    ]:
        reject_logged_change(project, 1, old, new)
    j = job(project, "imod", aligned)
    ok(project, j)
    src, dst = [
        s
        for s in jobs.logs(project, j)["log"].encode().splitlines()
        if b"Min, max, mean:" in s
    ]
    for old, new in [
        (b"cutoff = 0.3500", b"cutoff = 0.2500"),
        (b"alpha tilt of 0.0", b"alpha tilt of 1.0"),
        (src, src.replace(src.split()[-3], b"-2.444")),
        (dst, dst.rsplit(None, 1)[0] + b" 1.25"),
        (
            re.compile(
                rb"TILT: Tomographic reconstruction +\d\d-\w+-\d\d +\d\d:\d\d:\d\d"
            ),
            b"TILT: Tomographic reconstruction                        04-Mar-05  23:01:00",
        ),
    ]:
        reject_logged_change(project, j, old, new)


@both
def test_relion_contradictory_log(project, aligned):
    j = job(project, "relion", aligned)
    for old, new in [
        (b"  - P1\n", b"  - P11\n"),
        (b"applyCtf= 0", b"applyCtf= 0\n   - applyCtf= 1"),
        (b"  - P1\n", b"  - P1\n + Applying a tilt angle offset of 5 degrees\n"),
        (b"FourierCrop= 0", b"FourierCrop= 1"),
    ]:
        reject_logged_change(project, j, old, new)


@both
def test_recheck_records_and_inputs(project, aligned):
    a = ok(project, job(project, "imod", aligned))
    b = ok(project, job(project, "relion", aligned))
    exact = compare(project, a, b)
    previous = series.revisions(project)
    with storage.transaction(project) as db:
        # Replace individual otherwise valid fields as if storage were damaged.
        for trigger in (
            "immutable_revisions_UPDATE",
            "freeze_snapshot",
            "immutable_exposures_UPDATE",
            "immutable_logs_UPDATE",
        ):
            db.execute(f"DROP TRIGGER {trigger}")
        aid = storage.one(db, "SELECT attempt FROM revisions WHERE id=?", b)[0]
    for table, field, key, value, old, new in (
        (
            "revisions",
            "metadata",
            "id",
            b,
            '"native_axes":["x","y","z"]',
            '"native_axes":["x","x","z"]',
        ),
        ("revisions", "metadata", "id", b, '"center_xyz":[79.5', '"center_xyz":[69.5'),
        (
            "revisions",
            "metadata",
            "id",
            b,
            '"max_distance_A":0.0',
            '"max_distance_A":8.0',
        ),
        ("attempts", "snapshot", "id", aid, '"--x0","0.5"', '"--x0","1.5"'),
        ("attempts", "snapshot", "id", aid, '"5.1.1"', '"5.1.0"'),
        ("logs", "content", "attempt", aid, "Verified outputs", "Verified outpUts"),
        ("revisions", "metadata", "id", aligned, '"pixel_A":10.0', '"pixel_A":11.0'),
    ):
        query = f"UPDATE {table} SET {field}=? WHERE {key}=?"
        with storage.transaction(project) as db:
            record = storage.one(
                db, f"SELECT {field} FROM {table} WHERE {key}=?", value
            )[0]
            assert old in record
            db.execute(query, (record.replace(old, new, 1), value))
        with pytest.raises(ValueError, match="checksum"):
            compare(project, a, b)
        with pytest.raises(ValueError, match="checksum"):
            series.describe(project, aligned if value == aligned else b)
        if value == aligned:
            with pytest.raises(ValueError, match="checksum"):
                runner.run(project, 2)
        with storage.transaction(project) as db:
            db.execute(query, (record, value))
    assert compare(project, a, b) == exact
    with storage.transaction(project) as db:
        db.execute("UPDATE exposures SET defocus_A=25001 WHERE uid='e00'")
    for j in (2, 3):
        with pytest.raises(ValueError, match="agrees with original"):
            runner.run(project, j)
    with pytest.raises(ValueError, match="agrees with original"):
        compare(project, a, b)
    assert series.revisions(project) == previous


def test_cancel_after_native_exit(project, aligned):
    seal = native.seal
    before = series.revisions(project)

    def cancel_before_seal(ctx, product):
        assert jobs.cancel(project, 1) == {"cancelling": ctx.attempt}
        seal(ctx, product)

    with patch.object(native, "seal", cancel_before_seal):
        result = runner.run(project, 1)
    assert result["state"] == "cancelled"
    assert result["detail"] == "cancelled before publication"
    assert series.revisions(project) == before


@both
def test_previous_fit_is_rechecked_offline_and_before_launch(project, prepared):
    # Simulate an older validator accepting a wrong score. The checksum is
    # valid and the native detector pixels are correct throughout.
    first = re.compile(rb"( +1 +1 +1 +41\.19 +13\.50 +-?0\.00 +-?0\.00 +)\d+\.\d+")
    with patch("wedgetomo.fit_report._individual_scores"):
        with changed_output(first, rb"\g<1>11.40") as hit:
            rid = ok(project, job(project, "align", prepared))
        assert hit == [2]
        a = ok(project, job(project, "imod", rid))
        b = ok(project, job(project, "relion", rid))
        assert compare(project, a, b)["alignment"] == rid
    previous = series.revisions(project)
    with patch.object(Execution, "run") as execute:
        for j in (2, 3):
            with pytest.raises(ValueError, match="outlier"):
                runner.run(project, j)
        with pytest.raises(ValueError, match="outlier"):
            compare(project, a, b)
        execute.assert_not_called()
    assert series.revisions(project) == previous


@pytest.mark.parametrize(
    "engine", ["align", "imod", pytest.param("relion", marks=both)]
)
def test_publication_keeps_full_lineage(project, prepared, aligned, engine):
    """Lose an original or alignment before and during managed-object copying."""
    j = 1 if engine == "align" else job(project, engine, aligned)
    before = series.revisions(project)
    source = project / "objects" / prepared
    solution = project / "objects" / aligned
    saved = series.describe(project, aligned)
    commit = runner._commit
    copy = shutil.copyfileobj
    manifest = source / "bundle.json"
    content = manifest.read_bytes()
    target = "aligned.mrc" if engine == "align" else "volume.mrc"
    hits = []

    def before_commit(ctx, config, product):
        assert "WedgeTomo evidence" in ctx.log_text()
        assert b"25000" in content
        manifest.write_bytes(content.replace(b"25000", b"25001", 1))
        hits.append(manifest)
        return commit(ctx, config, product)

    try:
        with patch.object(runner, "_commit", before_commit):
            result = runner.run(project, j)
    finally:
        manifest.write_bytes(content)
    assert hits == [manifest] and result["state"] == "failed"
    assert "bundle.json" in result["detail"]
    assert series.revisions(project) == before
    losses = [source / "raw.mrc"]
    if engine != "align":
        losses.extend([solution / "aligned.mrc", solution / "fit.tlt"])
    moved = project / "held"
    for path in losses:
        hits.clear()

        def during_copy(inp, out, *args, lost=path, **kwargs):
            if str(out.name).endswith("/" + target):
                first = inp.read(1024 * 1024)
                assert len(first) == 1024 * 1024
                out.write(first)
                lost.rename(moved)
                hits.append(lost)
            copy(inp, out, *args, **kwargs)

        try:
            with patch.object(shutil, "copyfileobj", during_copy):
                result = runner.run(project, j)
        finally:
            if moved.exists():
                moved.rename(path)
        assert hits == [path] and result["state"] == "failed", result
        assert series.revisions(project) == before
        assert series.describe(project, aligned) == saved
    retry = runner.run(project, j, retry=True)
    assert retry["state"] == "succeeded" and retry["job"] == j
    assert len(series.revisions(project)) == len(before) + 1


def test_gnu_newstack_open_event_does_not_mask_other_log_damage(project, aligned):
    """The CPU GNU build can emit this one exact line ahead of the header."""
    detail = jobs.status(project, 1)["attempts"][0]
    directory = project / "objects" / aligned
    log = jobs.logs(project, 1)["log"]
    raw = log.rsplit("$ [", 1)[-1].split("\n", 1)[1].split("\nVerified outputs ")[0]
    lines = [line for line in raw.splitlines() if line.strip()]
    notice = next(line for line in lines if "NEW image file" in line)
    lines.remove(notice)
    with (
        mrcfile.open(directory / "selected.mrc") as a,
        mrcfile.open(directory / "aligned.mrc") as b,
    ):

        def check(text):
            alignment.check_stack_report(
                text, detail["id"], project / "runs" / detail["id"], a.data, b.data
            )

        for index in (2, 17):
            rows = lines[:index] + [notice] + lines[index:]
            text = "\n".join(rows)
            check(text)
            for bad in [
                text.replace(notice, notice.replace("aligned.mrc", "wrong.mrc")),
                text.replace(notice, ""),
                text.replace("canonical.xf", "local.xf"),
                text + "\n" + notice,
                text.replace("WedgeTomo", "another"),
                "\n".join(rows[:-1]),
                "\n".join([*rows[:19], rows[20], rows[19], *rows[21:]]),
            ]:
                with pytest.raises(ValueError):
                    check(bad)


def test_complete_bundle_notes_and_excluded_beads(project, bundle):
    from wedgetomo.fields import Block

    source = bundle / "bundle.json"
    document = json.loads(source.read_text())
    reason = "  superseded repeat\nDuplicate view discarded after acquisition"
    next(v for v in document["views"] if v["exclusion"])["exclusion"] = reason
    source.write_text(json.dumps(document))
    prepared = series.import_bundle(project, bundle)["revision"]
    aligned = ok(project, job(project, "align", prepared))
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, aligned)
    member = data.members["P1"]
    repeated = next(v for v in member.views if v.exclusion)
    assert repeated.exclusion == reason
    from wedgetomo.snapshot import Snapshot

    for case in ("drop", "residual", "omit"):
        record = member.model_dump()
        if case == "drop":
            record["projection_ids"] = record["projection_ids"][1:]
            next(v for v in record["views"] if v["id"] == member.included[0])[
                "exclusion"
            ] = "late edit"
        if case == "residual":
            next(m for m in record["metrics"] if m["name"] == "mean residual")[
                "value"
            ] = 2.75
        if case == "omit":
            record["assets"] = tuple(
                r for r in record["assets"] if r["role"] != "selected.mrc"
            )
        with pytest.raises(ValueError):
            Snapshot.freeze(
                data.header.provenance,
                (science.Member.model_validate(record),),
                data.blocks,
            )
    (track,) = member.tracks
    original = data.blocks[track.block]
    values = original.decode().copy()
    values[(values[:, 0] == 0) & (values[:, 1] == repeated.section), 2] += 0.75
    changed = Block.pack(values, original.spec.axes, original.spec.unit)
    edited = member.model_dump()
    edited["tracks"][0]["block"] = changed.spec.id
    with pytest.raises(ValueError, match="tracks disagree"):
        science.Member.model_validate(edited).check_blocks({changed.spec.id: changed})
