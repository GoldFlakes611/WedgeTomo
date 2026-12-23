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
    "damage", ["log", "hand", "axis", "mode", "pitch", "origin", "flags", "late"]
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
