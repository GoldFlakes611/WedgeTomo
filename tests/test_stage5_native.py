"""Pinned native companion readback, faithful re-export and refusal controls."""

import pytest
from entry_fixtures import IDS, INCLUDED, document, write
from test_stage5_entries import cli

from wedgetomo import intake


def test_imod_pair_semantic_join_and_reexport(project, tmp_path):
    from entry_fixtures import ANGLES, SHIFTS, asset

    from wedgetomo import metadata, storage

    root = tmp_path / "observations"
    doc = document(root, "unaligned")
    stack = doc["source"]
    # Forward rotations by -90 degrees about the center, not the array origin.
    stack["axis_deg"] = 90.0
    xf, tilts = root / "setB.xf", root / "setB.tlt"
    xf.write_text("".join(f"0 1 -1 0 {dx} {dy}\n" for dx, dy in SHIFTS))
    tilts.write_text("".join(f"{a}\n" for a in ANGLES))
    doc.update(
        format="wedge.intake/2",
        native={
            "profile": "imod-xf-5.1.12",
            "files": [asset(xf), asset(tilts)],
            "views": list(IDS),
            "source_sha256": stack["file"]["sha256"],
        },
    )
    path = write(root, doc)
    result = intake.inspect(path)
    assert result.status == "verified" and result.stage == "fitted"
    assert "apply-geometry" in result.eligible
    assert cli(path) == (0, result.model_dump(mode="json"))
    preview = intake.preview(project, path)
    published = intake.ingest(project, path, expected=preview["receipt"])
    assert published["state"] == "succeeded", published
    outputs = project / published["folder"] / "attempt-001/outputs"
    assert [p.name for p in outputs.iterdir()] == ["intake.json"]
    assert preview["storage"]["browsing_asset_bytes"] == 0
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, published["revision"], "setB")
    m = data.members["setB"]
    assert m.included == INCLUDED
    for v, (dx, dy) in zip(m.views, SHIFTS, strict=True):
        assert v.transform.rigid.forward(1.125, -2.25) == (-2.25 + dx, -1.125 + dy)
    dest = tmp_path / "reopened"
    intake.export_native(data, project, dest)
    for p in (xf, tilts, root / stack["file"]["path"]):
        assert (dest / p.name).read_bytes() == p.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        intake.export_native(data, project, dest)
    tilts.unlink()
    assert intake.inspect(path).status == "incomplete"
    tilts.write_text("".join(f"{a}\n" for a in reversed(ANGLES)))
    doc["native"]["files"][1] = asset(tilts)
    assert intake.inspect(write(root, doc)).status == "contradictory"
    with pytest.raises(ValueError, match="tilt"):
        intake.preview(project, path)


def applied(folder, *, local):
    import json

    import numpy as np
    from entry_fixtures import PITCH, XY, asset, mrc, projection

    doc = document(folder, "resampled")
    source = doc["source"]
    original = source["file"]["sha256"]
    selected = [i for i, v in enumerate(source["views"]) if not v["exclusion"]]
    source.update(
        file=mrc(folder / "subset.mrc", np.stack([projection(i) for i in selected])),
        planes=[source["planes"][i] for i in selected],
    )
    grid = dict(
        basis="bilinear",
        domain="source-centered-A",
        start_A=[-3.5, -3.5],
        step_A=[7.0, 7.0],
        values_A=[[[1.0, -1.0], [3.0, 4.0]], [[4.0, -4.0], [10.0, 3.0]]],
    )
    table = dict(
        format="wedge.applied/1",
        series="setB",
        original_sha256=original,
        aligned_sha256=source["file"]["sha256"],
        xy=list(XY),
        pitch_A=PITCH,
        interpolation="bilinear",
        direction="source-to-aligned-centered-px",
        order="rotate-then-shift-plus-source-field",
        views=[
            dict(
                view=r["view"],
                plane_sha256=r["sha256"],
                angle_deg=source["views"][i]["tilt_deg"],
                rigid=dict(matrix=[0.8, -0.6, 0.6, 0.8], shift_px=[1.0, -0.25]),
                local=grid if local else None,
            )
            for i, r in zip(selected, source["planes"], strict=True)
        ],
    )
    path = folder / "applied.json"
    path.write_text(json.dumps(table))
    doc.update(
        format="wedge.intake/2",
        native=dict(
            profile="wedge-applied-1",
            files=[asset(path)],
            source_sha256=source["file"]["sha256"],
            views=list(INCLUDED),
        ),
    )
    return doc, table


@pytest.mark.parametrize("local", [False, True])
def test_applied_geometry_with_no_original_stack(project, tmp_path, local):
    from wedgetomo import image_steps, snapshot, transfer

    folder = tmp_path / "data"
    doc, table = applied(folder, local=local)
    path = write(folder, doc)
    report = intake.inspect(path)
    assert report.status == "verified", report.issues
    assert ("reconstruct" in report.eligible) is (not local)
    assert "apply-geometry" not in report.eligible and "fit" not in report.eligible
    assert "resample" in report.applied
    assert cli(path) == (0, report.model_dump(mode="json"))
    result = intake.ingest(
        project, path, expected=intake.preview(project, path)["receipt"]
    )
    assert result["state"] == "succeeded", result
    src = project / result["metadata_snapshot"]["path"]
    for assets in (project, None):
        obj = transfer.ingest(project, src, assets=assets)
        assert obj["state"] == "succeeded", obj
        data = snapshot.read(project / obj["metadata_snapshot"]["path"])
        m = data.members["setB"]
        assert m.stage == "resampled" and m.aligned_ids == INCLUDED and not m.stack
        tr = m.views[0].transform
        # At (1,-1) centered px the 2-D bilinear fractions are (3/4,1/4).
        # The four weights (3,9,1,3)/16 give a (4, 2.375) Å displacement.
        block = data.blocks[tr.local.block] if local else None
        dx, dy = (4.0, 2.375) if local else (0.0, 0.0)
        assert tr.forward(6.5, 3.5, block) == pytest.approx(
            (7.9 + dx / 1.75, 4.05 + dy / 1.75), abs=1e-12, rel=0
        )
        if local:
            with pytest.raises(ValueError, match="inverse"):
                tr.inverse(6.5, 3.5)
            with pytest.raises(ValueError, match="outside"):
                tr.forward(0.0, 0.0, block)
        with pytest.raises(ValueError, match="unapplied"):
            image_steps.fitted_source(m)
        if assets:
            dest = tmp_path / "restored"
            intake.export_native(data, project, dest)
            assert intake.inspect(dest / "intake.json") == report
    import json

    from entry_fixtures import asset

    table["views"].reverse()
    sidecar = folder / "applied.json"
    sidecar.write_text(json.dumps(table))
    doc["native"]["files"] = [asset(sidecar)]
    invalid = intake.inspect(write(folder, doc))
    assert invalid.status == "contradictory" and not invalid.eligible
    assert cli(path) == (1, invalid.model_dump(mode="json"))
    sidecar.unlink()
    limited = intake.inspect(path)
    assert limited.status == "incomplete" and not limited.eligible
    assert limited.submitted.series == "setB"
    assert cli(path) == (1, limited.model_dump(mode="json"))


def test_aligned_external_ctf_remains_inspectable(project, tmp_path):
    from wedgetomo import snapshot, tilt_job

    doc = document(tmp_path, "resampled")
    source = doc["source"]
    source["ctf_correction"] = "external phase flip"
    path = write(tmp_path, doc)
    assert intake.inspect(path).status == "contradictory"
    source["state"] = "motion-corrected-unweighted-ctf-applied"
    result = intake.inspect(write(tmp_path, doc))
    assert result.status == "verified" and "ctf" in result.applied
    assert not result.eligible and "alignment" in result.applied
    assert "reconstruct" in {b.operation for b in result.blocked}
    job = intake.ingest(
        project, path, expected=intake.preview(project, path)["receipt"]
    )
    assert job["state"] == "succeeded", job
    data = snapshot.read(project / job["metadata_snapshot"]["path"])
    with pytest.raises(ValueError, match="CTF"):
        tilt_job.parameters(data.members["setB"], dict(thickness_px=32))


def test_signed_relion_stack_and_named_sections(tmp_path):
    import json

    import numpy as np
    from entry_fixtures import asset, mrc, sha

    folder = tmp_path / "relion"
    doc = document(folder, "resampled")
    views = []
    names = []
    planes = []
    records = []
    data = []
    global_star = folder / "global.star"
    global_star.write_text("""data_global

loop_
_rlnTomoName
_rlnTomoTiltSeriesStarFile
_rlnTomoTiltSeriesPixelSize
_rlnTomoHand
_rlnVoltage
_rlnSphericalAberration
_rlnAmplitudeContrast
S4 views.star 1.75 0 300.0 2.7 0.07
""")
    lines = [
        """data_S4

loop_
_rlnMicrographName
_rlnMicrographPreExposure
_rlnDefocusU
_rlnDefocusV
_rlnDefocusAngle
_rlnTomoXTilt
_rlnTomoYTilt
_rlnTomoZRot
_rlnTomoXShiftAngst
_rlnTomoYShiftAngst"""
    ]
    for i in range(11):
        uid = f"tilt-{i}"
        rank = 11 - i
        theta = 10 * i - 50
        prior = 2 * (rank - 1)
        views.append(
            dict(
                id=uid,
                acquisition=rank,
                section=i,
                tilt_deg=theta,
                exclusion=None,
                prior_e_A2=prior,
                exposure_e_A2=2,
            )
        )
        pixels = np.zeros((512, 512), dtype="<f4")
        pixels[42, 35 + i] = i + 1
        data.append(pixels)
        digest = sha(pixels.tobytes())
        planes.append(dict(view=uid, sha256=digest))
        name = f"view{i:04}.mrc"
        names.append(mrc(folder / name, pixels))
        records.append(
            dict(
                id=uid,
                exposure=uid,
                acquisition=rank,
                file=name,
                angle_deg=theta,
                original_section=i,
                prior_e_A2=prior,
                aligned_plane_sha256=digest,
            )
        )
        lines.append(f"{name} {prior} 0 0 0 0 {theta} 0 -0.875 -0.875")
    per_view = folder / "views.star"
    per_view.write_text("\n".join(lines) + "\n")
    table = folder / "relion-sections.json"
    table.write_text(
        json.dumps(
            dict(
                views=records,
                optics="Inactive STAR hand and defocus columns are zero sentinels. CTF and dose weighting are off.",
            )
        )
    )
    stack = mrc(folder / "aligned.mrc", np.stack(data))
    doc["source"].update(views=views, file=stack, planes=planes, xy=[512, 512])
    doc["source"]["optics"]["amplitude_contrast"] = 0.07
    doc.update(
        format="wedge.intake/2",
        native=dict(
            profile="relion-aligned-5.1.1-e7823d2",
            views=[v["id"] for v in views],
            source_sha256=stack["sha256"],
            files=[asset(global_star), asset(per_view), asset(table), *names],
        ),
    )
    report = intake.inspect(write(folder, doc))
    assert report.status == "verified", report.issues
    assert report.eligible == ("reconstruct",) and "alignment" in report.applied
    wrong = per_view.read_text().replace("-0.875", "0.875", 1)
    per_view.write_text(wrong)
    doc["native"]["files"][1] = asset(per_view)
    result = intake.inspect(write(folder, doc))
    assert result.status == "contradictory" and "projection" in str(result.issues)
    per_view.write_text("\n".join(lines) + "\n")
    doc["native"]["files"][1] = asset(per_view)
    doc["native"]["files"].pop()
    missing = intake.inspect(write(folder, doc))
    assert missing.status == "incomplete" and missing.missing == ("view0010.mrc",)


def test_global_ctf_recovery_and_correction_boundary(tmp_path):
    import json
    from xml.etree import ElementTree as ET

    import mrcfile
    import numpy as np
    from entry_fixtures import sha
    from test_warp import focus_doc

    folder = tmp_path / "ctf"
    doc = document(folder, "views")
    (folder / "proc").mkdir()
    (folder / "movies").mkdir()
    source = doc["source"]
    source.update(xy=[512, 512], pitch_A=2)
    source["optics"]["amplitude_contrast"] = 0.07

    def stamp(name):
        return dict(path=name, sha256=sha((folder / name).read_bytes()))

    def params(root, group, **values):
        field = ET.SubElement(root, group)
        for k, v in values.items():
            ET.SubElement(field, "Param", Name=k, Value=str(v))

    settings = ET.Element("Settings")
    params(
        settings,
        "Import",
        DataFolder="movies",
        ProcessingFolder="proc",
        Extension="*.mrc",
        BinTimes=0,
        PixelSize=2,
        DosePerAngstromFrame=0,
        CorrectGain=False,
        GainPath="",
        GainFlipX=False,
        GainFlipY=False,
        GainTranspose=False,
        CorrectDefects=False,
        DefectsPath="",
        DoRecursiveSearch=False,
    )
    params(settings, "Grids", CTFX=1, CTFY=1, CTFZ=1)
    params(
        settings,
        "CTF",
        Window=256,
        RangeMin=30,
        RangeMax=10,
        Voltage=300,
        Cs=2.7,
        Amplitude=0.07,
        ZMin=0.5,
        ZMax=5,
        DoPhase=False,
        UseMovieSum=False,
    )
    files = []
    for path in ["frame.settings", "proc/ctf_movies.settings"]:
        (folder / path).write_bytes(ET.tostring(settings))
        files.append(stamp(path))
    ledger = []
    items = []
    for i, (view, record) in enumerate(
        zip(source["views"], source["images"], strict=True)
    ):
        alias = f"v{len(ledger):04}.mrc" if not view["exclusion"] else "retake.mrc"
        file = "movies/" + alias
        pixels = np.zeros((512, 512), dtype="<f4")
        pixels[213, i] = i + 1
        with mrcfile.new(folder / file) as f:
            f.set_data(pixels)
            f.voxel_size = 2
        record.update(file=stamp(file), plane_sha256=sha(pixels.tobytes()))
        if view["exclusion"]:
            continue
        ledger.append(
            dict(
                id=view["id"],
                exposure=view["id"],
                frames=1,
                sha256=record["file"]["sha256"],
                plane_sha256=[record["plane_sha256"]],
                dose_e_A2=view["exposure_e_A2"],
            )
        )
        items.append(
            dict(
                Path=alias,
                ProcessingStatus=1,
                Junk=None,
                Particles=None,
                Motion=None,
                Resolution=6.3,
                Defocus=2.1,
                Phase=0.0,
                AstigX=0.2347,
                AstigY=0.4415,
            )
        )
        xml = focus_doc(phase=0)
        xml.attrib.update(
            UnselectFilter="False",
            UnselectManual="null",
            Weight="1",
            MaskPercentage="-1",
            Bfactor="0",
            MagnificationCorrection="1, 0, 0, 1",
        )
        xml.find("PS1D").text = ";".join(f"{j / 256}|{j**2}" for j in range(128))
        params(
            xml,
            "OptionsCTF",
            Window=256,
            PixelSize=2,
            BinTimes=0,
            GainPath="",
            GainHash="",
            GainTranspose=False,
            GainFlipX=False,
            GainFlipY=False,
            DefectsPath="",
            DefectsHash="",
            EERGroupFrames=0,
            Voltage=300,
            Cs=2.7,
            Cc=2.7,
            Amplitude=0.07,
            DoPhase=False,
            ZMin=0.5,
            ZMax=5,
            GridDims="1,1,1",
            UseMovieSum=False,
            RangeMin=4 / 30,
            RangeMax=0.4,
            DosePerAngstromFrame=0,
            Dimensions="1024,1024,1",
        )
        name = "proc/" + alias.replace(".mrc", ".xml")
        (folder / name).write_bytes(ET.tostring(xml))
        files.append(stamp(name))
    (folder / "proc/processed_items.json").write_text(json.dumps(items))
    (folder / "inputs.json").write_text(
        json.dumps(
            dict(
                format="wedge.warp-input/1",
                series="setB",
                mode="ctf",
                pitch_A=2,
                xy=[512, 512],
                movie_dose=0,
                gain_sha256=None,
                phase=False,
                views=ledger,
            )
        )
    )
    files.extend([stamp("proc/processed_items.json"), stamp("inputs.json")])
    doc.update(
        format="wedge.intake/2",
        native=dict(profile="warp-ctf-2.0.0dev41", views=list(INCLUDED), files=files),
    )
    path = write(folder, doc)
    r = intake.inspect(path)
    assert r.status == "verified", r.issues
    assert (
        "ctf" in r.estimated and "ctf" not in r.applied and r.eligible == ("assemble",)
    )
    assert r.views[2].focus is None
    for v in r.views:
        if not v.exclusion:
            assert [
                v.focus.u_A,
                v.focus.v_A,
                v.focus.azimuth_deg,
                v.focus.phase_rad,
            ] == pytest.approx([23500.0, 18500.0, 31.0, 0.0])
    assert cli(path) == (0, r.model_dump(mode="json"))
    items[0]["ProcessingStatus"] = 0
    (folder / "proc/processed_items.json").write_text(json.dumps(items))
    files[-2] = stamp("proc/processed_items.json")
    bad = intake.inspect(write(folder, doc))
    assert bad.status == "contradictory" and not bad.eligible
    assert cli(path) == (1, bad.model_dump(mode="json"))
    (folder / "proc/v0000.xml").unlink()
    partial = intake.inspect(path)
    assert partial.status == "incomplete" and partial.missing == ("proc/v0000.xml",)
    assert cli(path) == (1, partial.model_dump(mode="json"))
