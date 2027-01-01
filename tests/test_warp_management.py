"""Read-only Warp manager contracts on ordered synthetic calibration records."""

import json
import shutil
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mrcfile
import numpy as np
import pytest
from PIL import Image

from wedgetomo import warp_management as manager
from wedgetomo.backend_settings import Settings


def request(tool: str, **values: Any) -> Settings:
    return Settings(
        format="wedge.native-settings/1",
        package="WarpTools",
        build="2.0.0dev41",
        tool=tool,
        parameters=values,
    )


def inputs(folder: Path):
    for child in ["raw", "proc", "proc/average", "mdoc"]:
        (folder / child).mkdir()
    (folder / "frame.settings").write_text(
        '<Settings><Import><Param Name="DataFolder" Value="raw"/>'
        '<Param Name="ProcessingFolder" Value="proc"/>'
        '<Param Name="Extension" Value="*.tif"/>'
        '<Param Name="PixelSize" Value="2"/>'
        '<Param Name="DoRecursiveSearch" Value="False"/></Import></Settings>'
    )
    md = [
        "ImageFile = asymmetric.mrc",
        "ImageSize = 20 16",
        "PixelSpacing = 2",
        "DataMode = 2",
        "[T = SerialEM: manager control]",
        "[T = Tilt axis angle = 12.5, binning = 1]",
        "",
    ]
    for i in [1, 3, 0, 2]:
        name = ("west", "south", "north", "east")[i]
        raw = folder / f"raw/{name}.tif"
        median = [30, 48, 50, 43][i]
        array = np.full((16, 20), median, dtype=np.uint8)
        array[7, 9] += 5
        Image.fromarray(array).save(raw)
        with mrcfile.new(folder / f"proc/average/{name}.mrc") as output:
            output.set_data(array.astype(np.float32))
            output.voxel_size = 2.0
        state = ["False", "True", "null", "null"][i]
        (folder / f"proc/{name}.xml").write_text(
            f'<Movie DataDirectory="raw" UnselectManual="{state}" MeanFrameMovement="{i / 4}" '
            f'CTFResolutionEstimate="{3 + i}" MaskPercentage="{2 * i}"><CTF>'
            f'<Param Name="Defocus" Value="{1 + i / 2}"/><Param Name="PhaseShift" Value="{i / 8}"/>'
            '<Param Name="DefocusDelta" Value="0.25"/>'
            f'<Param Name="DefocusAngle" Value="{i * 45}"/><Param Name="Cs" Value="2.7"/>'
            "</CTF></Movie>"
        )
        time = [3, 1, 0, 2][i]
        md.extend(
            [
                f"[ZValue = {i}]",
                f"TiltAngle = {[-23, -6, 2, 19][i]}",
                f"SubFramePath = C:\\detector\\{name}.tif",
                "NumSubFrames = 1",
                "Binning = 1",
                "ExposureDose = 2.5",
                f"PriorRecordDose = {time * 2.5}",
                f"DateTime = 15-Nov-2025 10:10:{time:02d}",
                "",
            ]
        )
    (folder / "mdoc/asymmetric.mrc.mdoc").write_text("\n".join(md) + "\n")


def processed(folder: Path, request: manager.Plan, directory: str):
    (folder / request.output).mkdir()
    rows = []
    for original, state in zip(request.originals, request.decisions, strict=True):
        xml = ET.parse(folder / original.xml.path)
        xml.getroot().set("DataDirectory", directory)
        flag = state.unselect_manual
        xml.getroot().set("UnselectManual", "null" if flag is None else str(flag))
        xml.write(folder / request.output / Path(original.xml.path).name)
        rows.append(dict(Path=state.filename, ProcessingStatus=1))
    (folder / request.output / "processed_items.json").write_text(json.dumps(rows))


def test_selection_reopens_tristate_and_preserves_physical_record(tmp_path):
    inputs(tmp_path)
    change = request(
        "change_selection",
        settings="frame.settings",
        invert=True,
        output_processing="new",
    )
    p = manager.plan(tmp_path, change)
    assert {d.filename: d.unselect_manual for d in p.decisions} == {
        "east.tif": None,
        "west.tif": True,
        "north.tif": None,
        "south.tif": False,
    }
    processed(tmp_path, p, "raw")
    result = manager.read(
        tmp_path, manager.Plan.model_validate_json(p.model_dump_json())
    )
    assert result.items[0].quality == p.originals[0].quality
    assert result == manager.Report.model_validate_json(result.model_dump_json())
    with pytest.raises(ValueError, match="fresh"):
        manager.plan(tmp_path, change)
    after = tmp_path / "new/west.xml"
    raw = after.read_text()
    after.write_text(raw.replace('Value="2.7"', 'Value="2.0"'))
    with pytest.raises(ValueError, match="CTF Cs"):
        manager.read(tmp_path, p)
    after.write_text(raw.replace('UnselectManual="True"', 'UnselectManual="null"'))
    with pytest.raises(ValueError, match="manual"):
        manager.read(tmp_path, p)
    after.write_text(raw)
    (tmp_path / "raw/east.tif").write_bytes(b"")
    with pytest.raises(ValueError, match="input changed"):
        manager.read(tmp_path, p)


def test_qc_accepts_exact_bounds_without_overriding_manual_status(tmp_path):
    inputs(tmp_path)
    cfg = request(
        "filter_quality",
        settings="frame.settings",
        defocus=[1.5, 2.5],
        resolution=[4, 4],
        phase=[0.125, 0.25],
        crap=[0, 6],
        motion=[0.25, 0.5],
        o="qc.star",
    )
    p = manager.plan(tmp_path, cfg)
    (match,) = [d for d in p.decisions if d.passes_qc]
    assert match.filename == "south.tif" and match.unselect_manual is True
    file = tmp_path / "qc.star"
    file.write_text(
        "data_\nloop_\n_rlnMicrographPath #1\n"
        + str(tmp_path / "proc/south.tif")
        + "\n"
    )
    r = manager.read(tmp_path, p)
    assert r.passed_qc == ("south.tif",)
    file.write_text(file.read_text().replace("south", "north"))
    with pytest.raises(ValueError, match="QC list"):
        manager.read(tmp_path, p)


def test_filter_identity_and_dispersion(tmp_path):
    inputs(tmp_path)
    particles = tmp_path / "count.star"
    particles.write_text("data_\nloop_\n_rlnMicrographName #1\nraw/north.tif\n")
    cfg = request(
        "filter_quality",
        settings="frame.settings",
        particles=[1],
        particles_star=["count.star"],
        astigmatism=[0.9, 1.1],
        output="list",
    )
    p = manager.plan(tmp_path, cfg)
    assert [d.astigmatism_sd for d in p.decisions] == pytest.approx([1] * 4)
    assert [d.filename for d in p.decisions if d.passes_qc] == ["north.tif"]
    particles.write_text(particles.read_text().replace("north", "north_copy"))
    with pytest.raises(ValueError, match="ambiguous particle"):
        manager.plan(tmp_path, cfg)


def test_relocation_requires_raw_identity_and_aligned_settings(tmp_path):
    inputs(tmp_path)
    shutil.copytree(tmp_path / "raw", tmp_path / "moved/copies")
    names = sorted("moved/copies/" + p.name for p in (tmp_path / "raw").iterdir())
    cfg = request(
        "move_data",
        settings="frame.settings",
        to="copies",
        new_settings="moved/after.settings",
        output_processing="moved/proc",
        input_data=names,
    )
    p = manager.plan(tmp_path, cfg)
    processed(tmp_path, p, "moved/copies")
    moved = tmp_path / "moved/after.settings"
    moved.write_text(
        (tmp_path / "frame.settings").read_text().replace('"raw"', '"copies"')
    )
    r = manager.read(tmp_path, p)
    assert all(i.movie.path in names for i in r.items)
    moved.write_text(moved.read_text().replace('Value="2"', 'Value="4"'))
    with pytest.raises(ValueError, match="relocated settings"):
        manager.read(tmp_path, p)


@pytest.mark.parametrize(
    "verb,opts",
    [
        ("change_selection", dict(select=True)),
        ("change_selection", dict(deselect=True, output_processing="proc")),
        ("filter_quality", dict(output="frame.settings")),
        ("filter_quality", dict(output="../list")),
        ("filter_quality", dict(output="list", ntilts=[2])),
        ("filter_quality", dict(histograms=True)),
        (
            "move_data",
            dict(to="other", new_settings="other.settings", output_processing="moved"),
        ),
    ],
)
def test_no_unsafe_mutations(tmp_path, verb, opts):
    inputs(tmp_path)
    original = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        manager.plan(tmp_path, request(verb, settings="frame.settings", **opts))
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == original


def ts():
    return request(
        "ts_import",
        frameseries="proc",
        mdocs="mdoc",
        tilt_exposure=2.5,
        o="tomos",
        auto_zero=True,
        min_ntilts=3,
    )


def test_import_order_signed_geometry_dose_and_mask_round_trip(tmp_path):
    inputs(tmp_path)
    p = manager.plan(tmp_path, ts())
    assert p.offset_deg == 2
    assert [v.acquisition for v in p.views] == [4, 2, 1, 3]
    assert p.views[1].omission == "manual"
    assert [v.prior_e_A2 for v in p.views] == [7.5, 2.5, 0, 5]
    output = tmp_path / p.output
    output.parent.mkdir()
    header = (
        "data_\nloop_\n_wrpMovieName #1\n_wrpAngleTilt #2\n_wrpAxisAngle #3\n"
        "_wrpDose #4\n_wrpAverageIntensity #5\n_wrpMaskedFraction #6\n"
    )
    body = (
        "../proc/west.tif 25 12.5 7.5 30 0\n"
        "../proc/north.tif 0 12.5 0 50 0.04\n"
        "../proc/east.tif -17 12.5 5 43 0.06\n"
    )
    output.write_text(header + body)
    (output.parent / "processed_items.json").write_text(
        json.dumps(
            [
                {
                    "Path": "asymmetric.tomostar",
                    "Tilts": [row.split()[0] for row in body.splitlines()],
                }
            ]
        )
    )
    result = manager.read(tmp_path, p)
    assert [r.tilt_deg for r in result.rows] == [25, 0, -17]
    assert [r.prior_e_A2 for r in result.rows] == [7.5, 0, 5]
    for wrong in (
        body.replace(" -17 ", " 17 "),
        body.replace(" 7.5 ", " 5 "),
        body.replace(" 12.5 ", " -12.5 "),
        body.replace("0.04", "4.0"),
        body.replace("north.tif", "west.tif"),
        "\n".join(body.splitlines()[::-1]),
    ):
        output.write_text(header + wrong)
        with pytest.raises(ValueError, match="TOMOSTAR"):
            manager.read(tmp_path, p)


@pytest.mark.parametrize(
    "before,after",
    [
        ("ExposureDose = 2.5", "ExposureDose = 2"),
        ("10:10:01", "10:10:00"),
        ("DateTime = 15-Nov-2025 10:10:02", ""),
        ("east.tif", "missing.tif"),
        ("north.tif", "west.tif"),
    ],
)
def test_refuse_ambiguous_or_missing_history(tmp_path, before, after):
    inputs(tmp_path)
    path = tmp_path / "mdoc/asymmetric.mrc.mdoc"
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError):
        manager.plan(tmp_path, ts())
