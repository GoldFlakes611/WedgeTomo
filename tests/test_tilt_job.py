"""Fixed-alignment reconstruction and deliberate physical readback failures."""

import os

import mrcfile
import numpy as np
import pytest
from entry_fixtures import PITCH, asset, document, mrc, sha, write

from wedgetomo import (
    intake,
    metadata,
    profiles,
    requests,
    services,
    storage,
    tilt_control,
)
from wedgetomo.execution import Execution
from wedgetomo.fields import Detector

native = pytest.mark.skipif(
    os.getenv("WEDGE_INTEGRATION") not in ("1", "imod"),
    reason="requires the qualified IMOD CPU build",
)

ANGLES = (-57.5, -41.0, -31.3, -12.0, 0.0, 0.0, 23.0, 39.5, 60.0)
W, H, D = 96, 64, 36


@pytest.mark.parametrize("native_map", [False, True])
def test_generated_statistics_recomputed_from_sections(tmp_path, native_map):
    import math
    import struct

    from wedgetomo import pixelio, tilt_statistics

    xyz = (64, 48, 8)
    data = np.random.default_rng(541).normal(4, 1, xyz[::-1]).astype("<f4")
    file = tmp_path / "map.mrc"
    pixelio.write_stack(file, xyz[:2], xyz[2], 2.5, data)
    image = bytearray(file.read_bytes())
    if native_map:
        struct.pack_into("<f", image, 216, -1.0)
        file.write_bytes(image)
    with file.open("rb") as stream:
        assert tilt_statistics.verify(stream, xyz, native=native_map) == np.float32(
            math.fsum(map(float, data.flat)) / data.size
        )
    for offset in (76, 80, 84, 216):
        altered = image.copy()
        # One storage unit, even if five significant digits in the log agree.
        altered[offset] ^= 1
        file.write_bytes(altered)
        with file.open("rb") as stream, pytest.raises(ValueError, match="statistics"):
            tilt_statistics.verify(stream, xyz, native=native_map)


def projections():
    stack = np.random.default_rng(7315).normal(size=(len(ANGLES), H, W)).astype("<f4")
    stack[:, :, :8] = 0
    stack[:, :, -8:] = 0
    return stack


def example(folder, kind):
    req = document(folder, kind)
    src = req["source"]
    stack = projections()
    shifts = [(i * 5) % 9 - 4 for i in range(len(stack))]
    views = [
        dict(
            id=f"cam{i}",
            section=i,
            acquisition=i + 1,
            tilt_deg=a,
            exclusion="repeat" if i == 4 else None,
            prior_e_A2=float(i),
            exposure_e_A2=1.0,
        )
        for i, a in enumerate(ANGLES)
    ]
    if kind == "fitted":
        stack = np.stack(
            [
                np.roll(im, -offset, axis=1)
                for im, offset in zip(stack, shifts, strict=True)
            ]
        )
        src["target_xy"] = [W, H]
        src["transforms"] = [
            dict(
                view=v["id"],
                rigid=dict(matrix=[1.0, 0.0, 0.0, 1.0], shift_px=[float(s), 0.0]),
            )
            for v, s in zip(views, shifts, strict=True)
        ]
    file = mrc(folder / "data.mrc", stack)
    src.update(
        xy=[W, H],
        file=file,
        views=views,
        planes=[
            dict(view=v["id"], sha256=sha(plane.tobytes()))
            for v, plane in zip(views, stack, strict=True)
        ],
    )
    if kind == "fitted":
        src["source_sha256"] = file["sha256"]
    return req


def start(project, folder, kind, edit=None):
    doc = example(folder, kind)
    if edit:
        edit(doc["source"])
    file = write(folder, doc)
    rec = intake.ingest(
        project, file, expected=intake.preview(project, file)["receipt"]
    )
    assert rec["state"] == "succeeded", rec
    return rec["revision"]


def request(rid, key="imod.tilt", **params):
    return requests.Request(
        format="wedge.science-request/1",
        profile=key,
        inputs=[requests.Target(series="setB", pins={profiles.get(key).role: rid})],
        parameters={"thickness_px": D, **params} if key == "imod.tilt" else params,
    )


def run(project, rid, key="imod.tilt", **params):
    query = request(rid, key, **params)
    preview = services.preview(project, query)
    assert preview.eligible == ["setB"], preview
    result = services.execute(project, query, expected=preview.receipt)
    task = result.tasks[0]
    assert result.state == "succeeded" and result.publication, task.model_dump()
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, task.revision)
        child = data.members["setB"]
        assert metadata.load(db, result.publication).members["setB"] == child
    return result.publication, child, data.header.provenance.execution


def test_missing_imod_is_separate_from_pixel_eligibility(
    project, tmp_path, monkeypatch
):
    rid = start(project, tmp_path / "aligned", "resampled")
    monkeypatch.delenv("IMOD_DIR", raising=False)
    monkeypatch.setenv("PATH", "")
    p = services.preview(project, request(rid))
    assert p.runtime.installation == "missing"
    assert not p.eligible and p.members[0].status == "fully-supported"


@pytest.mark.parametrize(
    "issue", ["ctf", "dose_weight", "order", "unresolved", "angles"]
)
def test_bad_tilt_does_not_start(project, tmp_path, monkeypatch, issue):
    def edit(src):
        if issue == "order":
            src["views"][0]["tilt_deg"] = 50.0
        elif issue == "angles":
            src["views"][4]["exclusion"] = None

    def never(*args, **kwargs):
        pytest.fail("native command attempted on blocked conversion")

    monkeypatch.setattr(Execution, "run", never)
    rid = start(
        project,
        tmp_path / "input",
        "unaligned" if issue == "unresolved" else "resampled",
        edit,
    )
    query = request(rid, **({issue: True} if issue in ("ctf", "dose_weight") else {}))
    preview = services.preview(project, query)
    assert preview.members[0].status == "unsupported"
    with pytest.raises(requests.Refused):
        services.execute(project, query, expected=preview.receipt)


@native
def test_direct_reconstruction_from_each_boundary_and_reopen(project, tmp_path):
    arrays = []
    for label in ("fitted", "resampled", "applied"):
        rid = start(
            project, tmp_path / label, "resampled" if label == "resampled" else "fitted"
        )
        if label == "applied":
            rid, _, _ = run(project, rid, "wedge.resample")
        _, m, trace = run(project, rid)
        assert m.stage == "volume" and trace.producer == "tilt"
        assert trace.commands[0].stdin == "tilt.in"
        effective = {p.name: p.value for p in trace.effective}
        assert effective["projection_resamplings"] == int(label == "fitted")
        paths = {a.role: project / a.path for a in m.assets}
        assert m.volume.shape_xyz == (W, H, D)
        assert m.volume.included == tuple(
            f"cam{i}" for i in range(len(ANGLES)) if i != 4
        )
        assert m.volume.physical((W - 1) / 2, (H - 1) / 2, (D - 1) / 2) == (
            0.0,
            0.0,
            0.0,
        )
        assert np.array_equal(np.loadtxt(paths["angles.tlt"]), np.delete(ANGLES, 4))
        with mrcfile.open(paths["tilt-input.mrc"]) as aligned:
            assert np.array_equal(aligned.data, np.delete(projections(), 4, axis=0))
        with (
            mrcfile.open(paths["tilt-raw.mrc"]) as raw,
            mrcfile.open(paths[m.volume.asset]) as f,
        ):
            assert f.data.shape == (D, H, W) and np.ptp(f.data) > 0
            assert np.array_equal(f.data, raw.data.transpose(1, 0, 2)[::-1])
            assert f.header.origin.tolist() == m.volume.origin_A
            assert f.voxel_size.tolist() == (PITCH,) * 3
            arrays.append(f.data.copy())
        frame = Detector(name="output", xy=(W, H), angpix=PITCH)
        angles = tuple(np.delete(ANGLES, 4))
        if label == "resampled":
            wrong = tmp_path / "different-fill.mrc"
            wrong.write_bytes(paths["tilt-input.mrc"].read_bytes())
            with mrcfile.mmap(wrong, mode="r+") as altered:
                lo, hi = float(altered.header.dmin), float(altered.header.dmax)
                altered.header.dmean = lo + (hi - lo) * 0.75
            with pytest.raises(ValueError, match="statistics disagree"):
                tilt_control.sample(wrong, paths["tilt-raw.mrc"], frame, D, angles)
        with pytest.raises(ValueError, match="backprojection disagrees"):
            tilt_control.sample(
                paths["tilt-input.mrc"],
                paths["tilt-raw.mrc"],
                frame,
                D,
                tuple(-a for a in angles),
            )
        # Reopen a standalone volume with its physical origin and no implied projection ledger.
        source = tmp_path / label
        path = source / "exported.mrc"
        path.write_bytes(paths[m.volume.asset].read_bytes())
        info = dict(
            kind="volume",
            file=asset(path),
            shape_xyz=[W, H, D],
            pitch_A=PITCH,
            axes="XYZ",
            projections=None,
            parent_sha256=None,
            included=[],
            origin_A=list(m.volume.origin_A),
        )
        cfg = write(source, dict(format="wedge.intake/1", series="setC", source=info))
        reopened = intake.ingest(
            project, cfg, expected=intake.preview(project, cfg)["receipt"]
        )
        assert reopened["state"] == "succeeded", reopened
        with storage.transaction(project, reading=True) as db:
            item = metadata.load(db, reopened["revision"]).members["setC"]
            assert item.volume.origin_A == m.volume.origin_A and not item.views
    assert all(np.array_equal(arrays[0], v) for v in arrays[1:])


@native
@pytest.mark.parametrize(
    "damage",
    [
        "log",
        "hand",
        "axis",
        "mode",
        "pitch",
        "origin",
        "flags",
        "late",
        "original-angle",
        "titles",
        "extra-title",
    ],
)
def test_bad_native_results_cannot_publish(project, tmp_path, monkeypatch, damage):
    import struct

    from wedgetomo import tilt_job

    rid = start(project, tmp_path / "input", "resampled")
    query = request(rid)
    preview = services.preview(project, query)
    original = Execution.run

    def change(ctx, stdin):
        text = original(ctx, stdin)
        if damage == "log":
            return text.replace("Cosine stretching is disabled", "")
        if damage == "late":
            (ctx.directory / "angles.tlt").write_text("0\n" * 8)
            return text
        raw = ctx.directory / tilt_job.RAW
        body = bytearray(raw.read_bytes())
        if damage == "hand":
            values = np.frombuffer(body, dtype="<f4", offset=1024).reshape(H, D, W)
            values[:] = values[:, ::-1, :].copy()
        elif damage == "axis":
            struct.pack_into("<3i", body, 64, 1, 3, 2)
        elif damage == "mode":
            struct.pack_into("<i", body, 12, 6)
        elif damage == "pitch":
            struct.pack_into("<f", body, 40, W * PITCH * 2)
        elif damage == "origin":
            struct.pack_into("<f", body, 196, 3.0)
        elif damage == "original-angle":
            struct.pack_into("<f", body, 176, -15.0)
        elif damage == "titles":
            struct.pack_into("<i", body, 220, 0)
        elif damage == "extra-title":
            body[304:312] = b"fallback"
        else:
            struct.pack_into("<I", body, 156, 13 | 32)
        raw.write_bytes(body)
        # Even a new file receipt must not substitute for physical readback.
        ctx.receipts[tilt_job.RAW] = ctx.seal(tilt_job.RAW)
        return text

    monkeypatch.setattr(Execution, "run", change)
    result = services.execute(project, query, expected=preview.receipt)
    assert result.state == "failed" and not result.publication
    task = result.tasks[0]
    assert task.number == 1 and not task.revision
    assert {
        "hand": "backprojection disagrees",
        "log": "incomplete reconstruction",
        "late": "staged output changed",
        "pitch": "pitch or origin",
        "origin": "pitch or origin",
    }.get(damage, "layout") in task.detail
    if damage == "hand":
        monkeypatch.setattr(Execution, "run", original)
        retry = services.retry(project, result.batch, ["setB"])
        assert retry.state == "succeeded" and retry.tasks[0].number == 2


@native
@pytest.mark.parametrize("change", ["sign", "subpixel", "cutoff", "depth", "none"])
def test_signed_readback_outside_uniform_sample_rows(
    project, tmp_path, monkeypatch, change
):
    source = tmp_path / "input"

    def narrow(item):
        stack = projections()
        stack[:, :3] = 0
        stack[:, 6:] = 0
        item["file"] = mrc(source / "narrow.mrc", stack)
        for row, image in zip(item["planes"], stack, strict=True):
            row["sha256"] = sha(image.tobytes())

    source_id = start(project, source, "resampled", narrow)
    original = Execution.run

    def interfere(ctx, stdin=None):
        if change in ("sign", "subpixel"):
            path = ctx.directory / "angles.tlt"
            angles = np.loadtxt(path)
            if change == "sign":
                angles *= -1
            else:
                angles[0] += 0.00001
            np.savetxt(path, angles, fmt="%.12f")
        if change == "cutoff":
            stdin.write_text(
                stdin.read_text().replace("RADIAL .35 .035", "RADIAL .351 .035")
            )
        text = original(ctx, stdin)
        if change == "depth":
            file = ctx.directory / "tilt-raw.mrc"
            with mrcfile.mmap(file, mode="r+") as v:
                v.data[:] = v.data[:, ::-1].copy()
            ctx.receipts[file.name] = ctx.seal(file.name)
        return text

    monkeypatch.setattr(Execution, "run", interfere)
    q = request(source_id)
    preview = services.preview(project, q)
    result = services.execute(project, q, expected=preview.receipt)
    task = result.tasks[0]
    if change == "none":
        assert task.revision and result.state == "succeeded"
    else:
        assert result.state == "failed" and not task.revision
        if change == "depth":
            assert "backprojection disagrees" in task.detail
        else:
            assert "staged file changed" in task.detail
            assert not (project / "runs" / task.attempt / "tilt-raw.mrc").exists()


@native
@pytest.mark.parametrize(
    "width,angles",
    [
        (1000, (-42.0, -29.0, 2.0, 23.0, 38.0)),
        (1120, (60.0, 33.0, 7.0, -11.0, -40.0)),
        (1200, (-55.0, -30.0, -22.0, 8.0, 37.0)),
        (32, (1.0, 1.001, 1.002)),
        (32, (78.0, 78.0011, 78.0022)),
    ],
)
def test_native_radial_half_bins_and_small_angle_steps(
    project, tmp_path, width, angles
):
    source = tmp_path / "input"

    def replace(item):
        stack = (
            np.random.default_rng(65784)
            .normal(size=(len(angles), H, width))
            .astype("<f4")
        )
        item["file"] = mrc(source / "boundary.mrc", stack)
        item["xy"] = [width, H]
        item["views"] = item["views"][: len(angles)]
        item["planes"] = item["planes"][: len(angles)]
        for v, p, a, im in zip(
            item["views"], item["planes"], angles, stack, strict=True
        ):
            v.update(tilt_deg=a, exclusion=None)
            p["sha256"] = sha(im.tobytes())

    source_id = start(project, source, "resampled", replace)
    run(project, source_id)


@native
def test_projection_at_far_edge_must_keep_signed_depth(project, tmp_path, monkeypatch):
    source = tmp_path / "input"
    width = 512
    angles = (-40.0, -20.0, 0.0, 20.0, 40.0)

    def replace(item):
        # Off-axis point on a constant background, visible in all five views.
        x = np.arange(width)[None, None, :]
        y = np.arange(H)[None, :, None]
        theta = np.deg2rad(angles)[:, None, None]
        u = (width - 1) / 2 - 218 * np.cos(theta) + 9 * np.sin(theta)
        stack = (2 + 8 * np.exp(-((x - u) ** 2 + (y - 13) ** 2) / 8)).astype("<f4")
        item["file"] = mrc(source / "outer.mrc", stack)
        item["xy"] = [width, H]
        item["views"] = item["views"][: len(angles)]
        item["planes"] = item["planes"][: len(angles)]
        for v, p, a, im in zip(
            item["views"], item["planes"], angles, stack, strict=True
        ):
            v.update(tilt_deg=a, exclusion=None)
            p["sha256"] = sha(im.tobytes())

    rid = start(project, source, "resampled", replace)
    _, member, _ = run(project, rid)
    paths = {a.role: project / a.path for a in member.assets}
    with mrcfile.open(paths[member.volume.asset]) as f:
        z, y, x = np.unravel_index(f.data.argmax(), f.data.shape)
        assert abs(z - (D - 1) / 2 - 9) <= 0.5
        assert y == 13 and abs(x - (width - 1) / 2 + 218) <= 0.5
    raw = paths["tilt-raw.mrc"]
    frame = Detector(name="edge", xy=(width, H), angpix=PITCH)
    report = tilt_control.sample(paths["tilt-input.mrc"], raw, frame, D, angles)
    assert report["samples"] == width * H * D
    changed = tmp_path / "copy.mrc"
    changed.write_bytes(raw.read_bytes())
    with mrcfile.mmap(changed, mode="r+") as f:
        # A single unsampled location, with unchanged extrema.
        f.data[11, 7, 3] += np.ptp(f.data) * 0.01
    with pytest.raises(ValueError, match="backprojection disagrees"):
        tilt_control.sample(paths["tilt-input.mrc"], changed, frame, D, angles)

    original = Execution.run

    def mirror(ctx, stdin):
        log = original(ctx, stdin)
        with mrcfile.mmap(ctx.directory / raw.name, mode="r+") as f:
            f.data[:] = f.data[:, ::-1, :].copy()
        ctx.receipts[raw.name] = ctx.seal(raw.name)
        return log

    monkeypatch.setattr(Execution, "run", mirror)
    query = request(rid)
    result = services.execute(
        project, query, expected=services.preview(project, query).receipt
    )
    assert result.state == "failed" and not result.publication
    assert "backprojection disagrees" in result.tasks[0].detail
    assert result.tasks[0].revision is None


@native
def test_fixed_tilt_execution_follows_geometry_across_transfer(
    project, tmp_path, monkeypatch
):
    import entry_fixtures
    from test_entry_contract import _copy, _rewrite

    from wedgetomo import snapshot, transfer

    monkeypatch.setattr(entry_fixtures, "PITCH", 2.414)
    rid = start(project, tmp_path / "input", "fitted")
    q = request(rid)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded", result
    job = result.tasks[0].revision
    path = _copy(project, job, tmp_path)
    dest = tmp_path / "other"
    storage.initialize(dest, "Reconstructed")
    imported = transfer.ingest(
        dest, path, assets=project, expected=storage.digest(path)
    )
    with storage.transaction(dest, reading=True) as db:
        volume = metadata.load(db, imported["revision"]).members["setB"].volume
        assert volume.voxel_A == (2.414,) * 3 and volume.shape_xyz == (W, H, D)
    for key, value in (
        ("thickness_px", D + 2),
        ("ctf", True),
        ("native_axes", [1, 3, 2]),
        ("projection_resamplings", 0),
        ("dose_weight", True),
        ("COSINTERP", 1),
    ):
        path = _copy(project, job, tmp_path)

        def change(m, e, key=key, value=value):
            next(x for x in e["effective"] if x["name"] == key).update(value=value)

        _rewrite(path, change)
        with pytest.raises(ValueError, match="execution settings"):
            snapshot.read(path)


@native
@pytest.mark.parametrize("kind", ["fitted", "resampled"])
def test_gathered_reconstruction_keeps_exact_input_and_native_depth(
    project, tmp_path, kind
):
    import shutil

    from test_entry_contract import _copy, _reject, _rewrite

    from wedgetomo import snapshot, transfer

    source = start(project, tmp_path / "input", kind)
    q = request(source)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    rid = result.publication
    target = tmp_path / "clean"
    bad = tmp_path / "wrong"
    storage.initialize(target, "Control")
    storage.initialize(bad, "Rejected")
    file = _copy(project, rid, tmp_path)
    assert (
        transfer.ingest(target, file, assets=project, expected=storage.digest(file))[
            "state"
        ]
        == "succeeded"
    )
    m = snapshot.read(file).members["setB"]
    for role in ("reconstruction.mrc", "tilt-input.mrc"):
        asset = m.resources()[role]
        other = project / ("flipped-" + role)
        shutil.copyfile(project / asset.path, other)
        with mrcfile.mmap(other, mode="r+") as f:
            f.data[:] = f.data[::-1].copy()
        new = storage.digest(other)
        assert new != asset.sha256

        def redirect(member, _, role=role, other=other, original=asset.sha256, new=new):
            row = next(r for r in member["assets"] if r["role"] == role)
            row.update(path=other.name, sha256=new)
            vol = member["volume"]
            vol["parents"] = [new if v == original else v for v in vol["parents"]]

        file = _copy(project, rid, tmp_path)
        _rewrite(file, redirect, new_receipt=True)
        _reject(bad, file, project, portable=False)
    for key, value in (("weighting", "dose-weighted"), ("algorithm", "SIRT")):
        file = _copy(project, rid, tmp_path)
        _rewrite(
            file,
            lambda member, _, key=key, value=value: member["volume"].update(
                {key: value}
            ),
            new_receipt=True,
        )
        _reject(bad, file, project, portable=False)


@native
def test_rehashed_native_pair_and_physical_report_require_projection_replay(
    project, tmp_path
):
    from test_entry_contract import _copy, _rebind

    from wedgetomo import snapshot, transfer

    source = start(project, tmp_path / "input", "fitted")
    q = request(source)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    dest = tmp_path / "receiver"
    storage.initialize(dest, "Receiver")

    def mirror(row, engine, meta, assets, replace):
        for role, shape, axis in (
            ("tilt-raw.mrc", (H, D, W), 1),
            ("reconstruction.mrc", (D, H, W), 0),
        ):
            original = (project / assets[role]["path"]).read_bytes()
            pixels = np.frombuffer(original, offset=1024, dtype="<f4").reshape(shape)
            flipped = np.flip(pixels, axis)
            assert not np.array_equal(pixels, flipped)
            replace(role, original[:1024] + flipped.tobytes())
            if role == "reconstruction.mrc" and "measurements" in meta:
                meta["measurements"]["plane_sha256"][role] = [
                    sha(v.tobytes()) for v in flipped
                ]

    def partial(path, omit):
        import shutil
        import tempfile
        from pathlib import Path

        data = snapshot.read(path)
        files = data.members["setB"].resources()
        missing = {files[name].path for name in omit}
        with tempfile.TemporaryDirectory(dir=tmp_path) as d:
            for loc in data.locations():
                if loc in missing:
                    continue
                target = Path(d) / loc
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(project / loc, target)
            transfer.ingest(dest, path, assets=Path(d), expected=storage.digest(path))

    def wrong_readout(row, engine, meta, assets, replace):
        log = (project / assets["tilt.log"]["path"]).read_text()
        lines = log.splitlines(keepends=True)
        i = [i for i, line in enumerate(lines) if "Pixel size:" in line][-1]
        assert PITCH == 1.75 and lines[i].count("1.75") == 3
        lines[i] = lines[i].replace("1.75", "1.7508", 1)
        replace("tilt.log", "".join(lines).encode())

    def wrong_plane(name):
        def change(row, engine, meta, assets, replace):
            hashes = meta["measurements"]["plane_sha256"][name]
            assert hashes[0] != hashes[-1]
            hashes.reverse()

        return change

    for name in ("tilt-input.mrc", "reconstruction.mrc"):
        path = _copy(project, result.tasks[0].revision, tmp_path)
        _rebind(project, path, wrong_plane(name))
        with pytest.raises(ValueError, match="rebuilt.*section ledger"):
            partial(path, (name,))

    def failed_log(row, engine, meta, assets, replace):
        replace("tilt.log", b"ERROR: reconstruction failed\n")

    for rev in (result.tasks[0].revision, result.publication):
        # Rebuild the selected projections from the surviving original fit,
        # even when the two contradictory volumes agree with each other.
        for mutate, omit, message in (
            (mirror, ("tilt-input.mrc",), "backprojection disagrees"),
            (mirror, ("tilt-input.mrc", "tilt-raw.mrc"), "backprojection disagrees"),
            (wrong_readout, ("tilt-raw.mrc",), "dimensions or sampling"),
            (mirror, (), "backprojection disagrees"),
            (failed_log, (), "unexpected IMOD"),
        ):
            path = _copy(project, rev, tmp_path)
            _rebind(project, path, mutate)
            with pytest.raises(ValueError, match=message):
                partial(path, omit)

    example = _copy(project, result.tasks[0].revision, tmp_path)
    original = snapshot.read(example).members["setB"]
    printed = (project / original.resources()["tilt.log"].path).read_text()
    mode = [line for line in printed.splitlines() if line.startswith("Mode:")][-1]
    for old, new in (
        (mode, mode.replace(mode.split()[-3], "-449.14")),
        ("Data mode of output file is 2", "Data mode of output file is 0"),
        (
            "Radial weighting function Gaussian",
            "64.00\n Radial weighting function Gaussian",
        ),
        ("Mode:  2", "Mode:  6"),
        ("Global alpha tilt of 0.0", "Global alpha tilt of 3.0"),
    ):
        path = _copy(project, result.tasks[0].revision, tmp_path)

        def altered(row, engine, meta, assets, replace, old=old, new=new):
            text = (project / assets["tilt.log"]["path"]).read_text()
            assert old in text
            replace("tilt.log", text.replace(old, new).encode())

        _rebind(project, path, altered)
        with pytest.raises(ValueError, match="unexpected IMOD"):
            transfer.ingest(dest, path, assets=project, expected=storage.digest(path))

    for change in (
        {"samples": 1},
        {"minimum": -2000.0},
        {"resampling_count": 2},
        {"resampling_count": True},
        {"peak_error": 0.0005},
        {"rms_error": 0.09},
        {"maximum": None},
        {"extra": False},
        {"anchor_rms_error": 0.0},
    ):
        path = _copy(project, result.tasks[0].revision, tmp_path)

        def changed(row, engine, meta, assets, replace, change=change):
            meta["measurements"].update(change)

        _rebind(project, path, changed)
        snapshot.read(path)
        with pytest.raises(ValueError, match="measurements|reported errors"):
            transfer.ingest(dest, path, assets=project, expected=storage.digest(path))
    with storage.transaction(dest, reading=True) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


@native
def test_collected_volume_retains_density_and_native_axes_without_manifest(
    project, tmp_path
):
    import struct

    from test_entry_contract import _copy, _rebind, _reject

    from wedgetomo import snapshot, transfer

    source = start(project, tmp_path / "input", "resampled")
    q = request(source)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    rid = result.publication
    dest = tmp_path / "receiver"
    storage.initialize(dest, "Receiver")
    for tag in ("no-density", "rename", "axes", "pitch", "origin", "mode", "signed"):

        def corrupt(row, engine, meta, assets, replace, tag=tag):
            role = "reconstruction.mrc"
            if tag == "rename":
                row["volume"]["asset"] = assets[role]["role"] = "adopted.mrc"
                row["history"].pop()
                row["volume"]["filter"] = None
                return
            row["density"] = None
            if tag == "signed":
                row["volume"]["axes_crs"] = [1, 2, -3]
            elif tag != "no-density":
                raw = bytearray((project / assets[role]["path"]).read_bytes())
                fmt, offset, value = {
                    "axes": ("<3i", 64, (3, 2, 1)),
                    "pitch": ("<3f", 40, (W, H, D)),
                    "origin": ("<3f", 196, (20.0, 30.0, 40.0)),
                    "mode": ("<i", 12, (1,)),
                }[tag]
                struct.pack_into(fmt, raw, offset, *value)
                replace(role, raw)

        path = _copy(project, rid, tmp_path)
        _rebind(project, path, corrupt)
        _reject(dest, path, project)

    def mirror(row, engine, meta, assets, replace):
        role = "reconstruction.mrc"
        raw = (project / assets[role]["path"]).read_bytes()
        a = np.frombuffer(raw, dtype="<f4", offset=1024).reshape(D, H, W)
        replace(role, raw[:1024] + a[::-1].tobytes())
        # Withhold only the intake document, leaving both volume files available.
        assets["intake.json"]["path"] = "absent.json"

    path = _copy(project, rid, tmp_path)
    _rebind(project, path, mirror)
    snapshot.read(path)
    with pytest.raises(ValueError, match="canonical voxels"):
        transfer.ingest(dest, path, assets=project, expected=storage.digest(path))
