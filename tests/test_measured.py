"""Asymmetric, repeated-angle microscope metadata without synthetic landmarks."""

import hashlib
import json
from pathlib import Path

import mrcfile
import numpy as np
import pytest

from wedgetomo.measured import Series, read_series
from wedgetomo.measured_audit import audit, inspect
from wedgetomo.storage import digest


def parse(data):
    return Series.model_validate_json(json.dumps(data))


@pytest.fixture
def record(tmp_path):
    def asset(name):
        path = tmp_path / name
        if not path.exists():
            path.write_text(name)
        return dict(path=name, sha256=digest(path))

    data = np.arange(90, dtype="f4").reshape(3, 5, 6)
    with mrcfile.new(tmp_path / "stack.mrc", data=data) as file:
        file.set_image_stack()
        file.voxel_size = 2
    cal = dict(
        angpix=2,
        origin="measured",
        evidence=asset("metadata"),
        prior_angpix=None,
        reason=None,
    )
    return dict(
        profile="wedge.measured/1",
        series_id="test",
        coordinates="right-handed-xyz-centered",
        acquisition=dict(
            detector_xy=[6, 5],
            sampling=cal,
            voltage_kv=None,
            nominal_axis_deg=-91,
            metadata=asset("metadata"),
        ),
        defocus_hand=None,
        physical_hand=None,
        binning=1,
        binned_angpix=2,
        sampling=cal.copy(),
        prepared_xy=[6, 5],
        stack_xy=[6, 5],
        stack=asset("stack.mrc"),
        gain=None,
        motion=None,
        applied=[],
        ctf_corrected=False,
        dose_weighted=False,
        fit=dict(
            model="global-rigid-fixed-tilts",
            axis_deg=-90,
            method="tracks",
            producer="test",
            observations=24,
            mean_residual_nm=0.2,
            tracks=asset("tracks"),
            transforms=asset("xf"),
            diagnostics=asset("log"),
        ),
        views=[
            dict(
                id=f"v{order}",
                section=i,
                acquisition=order,
                movie=asset(f"{order}.tif"),
                frames=1,
                nominal_deg=angle,
                effective_deg=angle,
                pre_exposure_e_A2=None,
                dose_evidence=None,
                ctf=None,
                exclusion="drift" if i == 1 else None,
                plane_sha256=hashlib.sha256(data[i].tobytes()).hexdigest(),
                transform=dict(matrix=[0, -1, 1, 0], shift_px=[1.25, -3.5]),
            )
            for i, (order, angle) in enumerate([(3, -30), (1, -30), (2, 60)])
        ],
        volumes=[],
        provenance=[asset("log")],
    )


def test_identity_and_projection(record, tmp_path):
    series = parse(record)
    assert series.included == ("v3", "v2")
    assert series.applied == ()
    transform = series.views[0].transform
    assert transform.forward(7, -2) == (3.25, 3.5)
    assert transform.inverse(3.25, 3.5) == (7, -2)
    assert series.views[0].project_A(4, 7, 12) == pytest.approx(
        (2 * 3**0.5 - 6, 7), abs=1e-12
    )
    assert audit(series, tmp_path) == 8
    path = tmp_path / "record.json"
    path.write_text(series.model_dump_json())
    pin = digest(path)
    assert read_series(path, pin) == series
    assert inspect(path, tmp_path, pin)["excluded"] == {"v1": "drift"}
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="digest"):
        read_series(path, pin)
    path.write_text('{"series_id":"a","series_id":"b"}')
    with pytest.raises(ValueError, match="duplicate JSON"):
        read_series(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("views.0.acquisition", 2),
        ("views.1.id", "v2"),
        ("views.0.section", 1),
        ("views.0.effective_deg", 30),
        ("views.1.transform.matrix", [0, 1, 1, 0]),
        ("views.1.transform.matrix", [0, 1, -1, 0]),
        ("views.1.transform.shift_px", [0, float("inf")]),
        ("fit.axis_deg", 90),
        ("fit.model", "local"),
        ("sampling.angpix", 0),
        ("sampling.angpix", 3),
        ("sampling.origin", "override"),
        ("binning", 2),
        ("views.1.pre_exposure_e_A2", 0),
        ("views.2.movie.path", "../file"),
        ("stack.path", "/data"),
        ("views.2.frames", True),
        ("views.0.frames", 2),
        ("coordinates", "left-handed"),
        ("physical_hand", {"result": "negative"}),
        ("dose_weighted", True),
        ("ctf_corrected", 0),
        ("applied", ["alignment", "alignment"]),
        ("applied", ["motion"]),
        ("applied", ["alignment", "gain"]),
        ("fit", None),
        ("profile", "wedge.measured/2"),
        ("stack_xy", [5, 6]),
        ("provenance.0.sha256", "0" * 64),
    ],
)
def test_invalid(record, key, value):
    target = record
    *parents, last = key.split(".")
    for part in parents:
        target = target[int(part) if part.isdigit() else part]
    target[last] = value
    with pytest.raises(ValueError):
        parse(record)


def test_unknown_and_override(record):
    record["fit"] = None
    for view in record["views"]:
        view["transform"] = None
    record["sampling"].update(
        origin="override", prior_angpix=2.5, reason="scale bar calibration"
    )
    assert parse(record).sampling.prior_angpix == 2.5
    record["applied"] = ["alignment"]
    with pytest.raises(ValueError, match="without estimate"):
        parse(record)


@pytest.mark.parametrize("change", ["sampling", "origin", "axes", "plane", "nonfinite"])
def test_rehashed_grid(record, tmp_path, change):
    path = tmp_path / "stack.mrc"
    with mrcfile.open(path, "r+") as f:
        if change == "sampling":
            f.voxel_size = 2.1
        elif change == "origin":
            f.header.origin.x = 0.5
        elif change == "axes":
            f.header.mapc, f.header.mapr = 2, 1
        elif change == "plane":
            f.data[:] = f.data.copy()[::-1]
        else:
            f.data[2, 1, 0] = np.nan
    record["stack"]["sha256"] = digest(path)
    with pytest.raises(ValueError, match=change):
        audit(parse(record), tmp_path)


def test_reordered_or_missing(record, tmp_path):
    series = parse(record)
    record["views"].reverse()
    with pytest.raises(ValueError, match="stack order"):
        parse(record)
    path = tmp_path / "tracks"
    path.write_text("edited")
    with pytest.raises(ValueError, match="changed asset"):
        audit(series, tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        audit(series, tmp_path)
    path.symlink_to(Path("log"))
    with pytest.raises(ValueError, match="unsafe"):
        audit(series, tmp_path)


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize(
    "conflict",
    [
        "gain-stack",
        "movie-volume",
        "movie-gain",
        "stack-volume",
        "gain-volume",
        "movie-stack",
    ],
)
def test_distinct_pixel_roles(record, alias, conflict):
    record["applied"] = ["gain", "alignment"]
    record["gain"] = dict(path="flat.mrc", sha256="a" * 64)
    record["volumes"] = [
        dict(
            file=dict(path="vol.mrc", sha256="b" * 64),
            shape_xyz=[6, 5, 4],
            angpix=2,
            producer="test",
            weighting="none",
            stack_sha256=record["stack"]["sha256"],
            included_ids=["v3", "v2"],
        )
    ]
    assert parse(record).volumes[0].shape_xyz == (6, 5, 4)
    roles = dict(
        gain=record["gain"],
        stack=record["stack"],
        movie=record["views"][0]["movie"],
        volume=record["volumes"][0]["file"],
    )
    first, second = conflict.split("-")
    roles[first].update(roles[second])
    if alias:
        roles[first]["path"] = "independent-name.dat"
    with pytest.raises(ValueError, match="pixel role"):
        parse(record)
