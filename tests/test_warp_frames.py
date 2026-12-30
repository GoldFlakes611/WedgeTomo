"""Pure film controls. Synthetic native files exercise readback without Warp."""

import json
import math
import struct
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_warp import grid

from wedgetomo import warp_frames as wf
from wedgetomo.backend_settings import Settings


def settings(command="fs_motion", **options):
    return Settings(
        format="wedge.native-settings/1",
        package="WarpTools",
        tool=command,
        build="2.0.0dev41",
        parameters={"settings": "frame.settings", **options},
    )


def film(**kwargs):
    values = dict(
        name="v0000.mrc",
        xy=(512, 512),
        frames=7,
        pitch_A=4.0,
        exposure_e_A2=42.0,
        prior_e_A2=9.0,
    )
    return wf.FrameSpec(**(values | kwargs))


@pytest.mark.parametrize("setting", [42.0, -6.0, 0.0])
def test_skips_parity_and_midpoint_are_independent(setting):
    spec = film(native_exposure=setting)
    p = wf.plan(
        spec,
        settings(
            averages=True,
            average_halves=True,
            skip_first=1,
            skip_last=1,
            grid=[1, 1, 3],
        ),
    )
    assert wf.Plan.model_validate_json(p.model_dump_json()) == p
    assert [f.half for f in p.ledger] == [
        None,
        "even",
        "odd",
        "even",
        "odd",
        "even",
        None,
    ]
    assert [f.retained for f in p.ledger] == [None, 0, 1, 2, 3, 4, None]
    for j, f in enumerate(p.ledger):
        assert f.index == j
        assert f.prior_e_A2 == 9 + 6 * j
        assert f.time == pytest.approx(j / 6)
        if j in (0, 6):
            with pytest.raises(ValueError):
                f.transfer(0.1)
            continue
        expected = math.exp(-3 * 6 * (j + 0.5) * 0.1**2 / 4) if setting else 1.0
        assert f.transfer(0.1) == pytest.approx(expected)
        assert f.transfer(0) == 1.0
        with pytest.raises(ValueError):
            f.transfer(-0.1)


def test_nonuniform_dose_is_retained_but_never_approximated():
    vals = dict(frames=3, exposure_e_A2=3.0, frame_doses_e_A2=(0.5, 1.0, 1.5))
    with pytest.raises(ValueError, match="nonuniform"):
        film(**vals)
    p = wf.plan(film(**vals, native_exposure=0.0), settings(averages=True))
    assert [f.prior_e_A2 for f in p.ledger] == [9.0, 9.5, 10.5]
    assert [f.exposure_e_A2 for f in p.ledger] == [0.5, 1.0, 1.5]
    assert [f.bfactor_A2 for f in p.ledger] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("count", "arg"), [(7, -2), (7, 2), (7, 6), (7, 0), (7, 10), (0, 1)]
)
def test_eer_tail_or_miscount_refused(count, arg):
    with pytest.raises(ValueError):
        wf.eer_grouping(count, arg)


def test_eer_complete_groups_and_known_unsupported_worker():
    assert wf.eer_grouping(6, 3) == wf.eer_grouping(6, -2) == ((0, 2), (2, 4), (4, 6))
    with pytest.raises(ValueError, match="discard"):
        film(name="v.eer", eer_groups=-2)
    with pytest.raises(ValueError, match="unqualified"):
        film(name="v.eer", eer_groups=-1)


@pytest.mark.parametrize(
    "value",
    [
        dict(native_exposure=-7.0),
        dict(native_exposure=6.0),
        dict(frame_doses_e_A2=(1.0,)),
        dict(gain_flip_y=True),
        dict(name="raw/v.mrc"),
        dict(name="v.eer"),
        dict(eer_groups=2),
        dict(pitch_A=float("nan")),
    ],
)
def test_calibration_errors(value):
    with pytest.raises(ValueError):
        film(**value)


def test_motion_caps_global_knots_independently_of_local_depth():
    p = wf.plan(film(xy=(1536, 1536)), settings(grid=[2, 2, 9]))
    assert p.motion.requested == (2, 2, 9)
    assert p.motion.local_grid == (2, 2, 4)
    assert p.motion.global_grid == (1, 1, 7)
    small = wf.plan(film(), settings(grid=[2, 2, 6]))
    assert small.motion.local_grid == (1, 1, 1)
    assert small.motion.global_grid == (1, 1, 6)


@pytest.mark.parametrize(
    "options",
    [
        dict(skip_first=7),
        dict(skip_first=5, skip_last=1, average_halves=True),
        dict(skip_last=-1),
        dict(range_max=4.0),
    ],
)
def test_invalid_selection_or_nyquist(options):
    with pytest.raises(ValueError):
        wf.plan(film(), settings(averages=True, **options))


def test_ctf_grid_and_average_source():
    spec = film(xy=(1024, 1024), pitch_A=2.0)
    with pytest.raises(ValueError, match="temporal"):
        wf.plan(spec, settings("fs_ctf", range_max=5))
    with pytest.raises(ValueError, match="motion"):
        wf.plan(spec, settings("fs_export_micrographs", averages=True))
    p = wf.plan(spec, settings("fs_ctf", grid=[1, 1, 1], range_max=10, use_sum=True))
    assert p.fit.source == "frame_mean" and p.fit.loaded_frames == 7
    q = wf.plan(
        spec,
        settings(
            "fs_motion_and_ctf",
            m_grid=[1, 1, 3],
            c_grid=[1, 1, 1],
            out_averages=True,
            c_use_sum=True,
            c_range_max=10,
        ),
    )
    assert q.fit.source == "aligned_average" and q.fit.loaded_frames == 7


def params(doc, tag, **values):
    group = ET.SubElement(doc, tag)
    for key, value in values.items():
        ET.SubElement(group, "Param", Name=key, Value=str(value))


def raster(path, array, pitch, half=True):
    y, x = array.shape
    raw = bytearray(1024)
    struct.pack_into("<10i", raw, 0, x, y, 1, 12 if half else 2, 0, 0, 0, x, y, 1)
    struct.pack_into(
        "<6f3i2f",
        raw,
        40,
        x * pitch,
        y * pitch,
        pitch,
        90,
        90,
        90,
        1,
        2,
        3,
        array.min(),
        array.max(),
    )
    raw[208:216] = b"MAP DA\0\0"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw + array.astype("<f2" if half else "<f4").tobytes())


def fake_motion(root, pitch=4.0, exposure=0.0, count=5, export=True):
    cfg = ET.Element("Settings")
    cal = dict(
        PixelSize=pitch,
        DosePerAngstromFrame=-exposure,
        GainPath="",
        GainFlipX=False,
        GainFlipY=False,
        GainTranspose=False,
        DefectsPath="",
        BinTimes=0,
    )
    params(
        cfg,
        "Import",
        **cal,
        DataFolder="movies",
        ProcessingFolder="proc",
        CorrectGain=False,
        CorrectDefects=False,
        Extension="*.mrc",
    )
    (root / "frame.settings").write_bytes(ET.tostring(cfg))
    path = root / "proc"
    (path / "average").mkdir(parents=True, exist_ok=True)
    x, y = (
        [3.0 - j * 6 / (count - 1) for j in range(count)],
        [-3.0 + j * 6 / (count - 1) for j in range(count)],
    )
    early = math.hypot(x[1] - x[0], y[1] - y[0])
    doc = ET.Element(
        "Movie",
        Bfactor="0",
        Weight="1",
        UnselectFilter="False",
        UnselectManual="null",
        MagnificationCorrection="1, 0, 0, 1",
        MeanFrameMovement=str(early),
        CTFResolutionEstimate="0",
    )
    for name in (
        "DoseBfacs",
        "DoseWeights",
        "DoseBfacsDelta",
        "DoseBfacsAngle",
        "LocationBfacs",
        "LocationWeights",
    ):
        grid(doc, name, 1 if name.endswith("Weights") else 0)
    params(
        doc,
        "OptionsMovement",
        **cal,
        RangeMin=2 * pitch / 500,
        RangeMax=2 * pitch / 10,
        Bfactor=-500,
        GridDims="1,1,3",
        Dimensions=f"{512 * pitch},{512 * pitch},{count}",
    )
    grid(doc, "MovementX", 3, 0, -3)
    grid(doc, "MovementY", -3, 0, 3)
    grid(doc, "LocalMovementX", 0)
    grid(doc, "LocalMovementY", 0)
    (path / "average/v0000_motion.json").write_text(
        json.dumps({"0_0": {"x": x, "y": y}})
    )
    (path / "processed_items.json").write_text(
        json.dumps(
            [dict(Path="v0000.mrc", Motion=early, Resolution=None, ProcessingStatus=1)]
        )
    )
    if export:
        params(
            doc,
            "OptionsMovieExport",
            **cal,
            Dimensions="0,0,0",
            DoAverage=True,
            DoDenoise=True,
            DoStack=False,
            DoDeconv=False,
            DoDenoiseDeconv=False,
            StackGroupSize=1,
            HighpassAngstrom=0,
            SkipFirstN=0,
            SkipLastN=0,
        )
        even = np.indices((512, 512))[1] % 11
        odd = (np.indices((512, 512))[0] % 7) + 1
        for role, values in (("even", even), ("odd", odd), ("", count * (even + odd))):
            raster(path / "average" / role / "v0000.mrc", values, pitch)
    (path / "v0000.xml").write_bytes(ET.tostring(doc))
    return doc


def test_motion_readback_and_prior_identity(tmp_path):
    spec = film(frames=5, native_exposure=0.0)
    p = wf.plan(
        spec, settings(grid=[1, 1, 3], averages=True, average_halves=True, range_max=10)
    )
    fake_motion(tmp_path)
    r = wf.read(tmp_path, p)
    assert r.motion.track_A()[0] == (3.0, -3.0)
    assert r.motion.max_sample_error_A == 0.0
    assert r.exports.parity_peak == r.exports.parity_rms == 0.0
    assert wf.Report.model_validate_json(r.model_dump_json()) == r
    action = settings("fs_export_micrographs", averages=True, average_halves=True)
    q = wf.plan(spec, action, prior=r)
    assert wf.read(tmp_path, q, prior=r).motion == r.motion
    with pytest.raises(ValueError, match="prior"):
        wf.read(tmp_path, q)
    with pytest.raises(ValueError, match="changed"):
        wf.plan(spec.model_copy(update={"pitch_A": 3.0}), action, prior=r)
    with pytest.raises(ValueError, match="directly fitted"):
        wf.plan(spec, action, prior=wf.read(tmp_path, q, prior=r))


@pytest.mark.parametrize(
    "change", ["shift", "scale", "stale_ctf", "wrong_gain", "step", "order", "summary"]
)
def test_native_validation_refuses_disagreement(tmp_path, change):
    p = wf.plan(
        film(frames=5, native_exposure=0.0),
        settings(grid=[1, 1, 3], averages=True, average_halves=True, range_max=10),
    )
    doc = fake_motion(tmp_path)
    out = tmp_path / "proc"
    if change == "shift":
        doc.find("GridMovementX/Node").set("Value", "-3")
    elif change == "scale":
        raster(out / "average/v0000.mrc", np.indices((512, 512))[0], 4.0)
    elif change == "stale_ctf":
        ET.SubElement(doc, "OptionsCTF")
    elif change == "wrong_gain":
        doc.find("OptionsMovement/Param[@Name='GainFlipX']").set("Value", "True")
    elif change == "step":
        doc.set("MeanFrameMovement", "99")
    elif change == "order":
        f = out / "average/v0000_motion.json"
        raw = json.loads(f.read_text())
        raw["0_0"]["x"].reverse()
        f.write_text(json.dumps(raw))
    else:
        (out / "processed_items.json").write_text("[]")
    (out / "v0000.xml").write_bytes(ET.tostring(doc))
    with pytest.raises(ValueError):
        wf.read(tmp_path, p)
