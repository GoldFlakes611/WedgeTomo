"""Portable Etomo geometry and diagnostics without a local IMOD installation."""

import hashlib
import math

import mrcfile
import numpy as np
import pytest

from wedgetomo import backend_settings, warp_options
from wedgetomo import warp_etomo as et


def _source(folder):
    # Nonmonotone acquisition and a discarded acquisition between sections.
    y, x = np.indices((48, 64))
    data = np.stack([x + 3 * y + i * x * x for i in range(5)]).astype(np.float32)
    source = folder / "source.mrc"
    with mrcfile.new(source, data) as f:
        f.set_image_stack()
        f.voxel_size = 4
    views = tuple(
        et.View(
            id=f"v{i}",
            source_section=i + 2,
            acquisition=a,
            angle_deg=t,
            dose_e_A2=2,
            prior_e_A2=2 * (a - 1),
            enabled=i != 1,
            plane_sha256=hashlib.sha256(data[i]).hexdigest(),
        )
        for i, (t, a) in enumerate(
            zip((-51.234, -20, 4, 25.13, 49.3), (6, 4, 1, 2, 5), strict=True)
        )
    )
    inputs = et.Inputs(xy=(64, 48), pitch_A=4, axis_deg=11, views=views)
    return source, inputs


def _plan(g, method, **values):
    options = (
        {"patch_size": 110}
        if method == "patches"
        else {"fiducial_size": 4.2, "n_beads_target": 2}
    )
    return et.plan(g, et.Options(method=method, **options, **values))


@pytest.mark.parametrize("method", ["patches", "fiducials"])
def test_controls_preserve_enabled_ids_and_prior_dose(tmp_path, method):
    source, g = _source(tmp_path)
    p = _plan(g, method, initial_axis=-7.5, do_axis_search=True)
    assert [v.id for v in p.inputs.selected] == ["v0", "v2", "v3", "v4"]
    assert [v.prior_e_A2 for v in p.inputs.selected] == [10, 0, 2, 8]
    assert p.rawtlt == "-51.23\n4.00\n25.13\n49.30\n"
    assert "setupset.copyarg.pixel = 0.4" in p.directive
    assert "setupset.copyarg.rotation = -7.5" in p.directive
    assert "RotOption = -1\n" in p.directive
    if method == "patches":
        assert "SizeOfPatchesXandY = 27,27" in p.directive
        assert "IterateCorrelations = 4" in p.directive
    else:
        assert "setupset.copyarg.gold = 4.2" in p.directive
        assert "TargetNumberOfBeads = 2" in p.directive
    invocation = warp_options.compile(
        backend_settings.Settings(
            format="wedge.native-settings/1",
            package="WarpTools",
            build="2.0.0dev41",
            tool=p.tool,
            parameters={"settings": "tilt.settings", **p.parameters},
        )
    )
    assert invocation.argv[0] == p.tool and "--do_axis_search" in invocation.argv
    folder = tmp_path / "job"
    hashes = et.prepare(folder, source, p)
    assert hashes == tuple(v.plane_sha256 for v in g.selected)
    with mrcfile.mmap(folder / "S4.st", mode="r") as stack:
        assert stack.data.shape == (4, 48, 64)
        assert stack.voxel_size.tolist() == (4.0, 4.0, 4.0)
    assert p.steps_at(folder)[0].argv[-1] == "5"
    assert p.steps_at(folder)[1].argv == ("submfg", "align.com")
    p2 = et.plan(g, p.params, pass_index=2, fitted_axis_deg=10.74928)
    assert "RotOption = 0\n" in p2.directive and "rotation = 10.74928" in p2.directive
    assert p2.steps[0].argv[-1] == ("5" if method == "patches" else "0")
    with pytest.raises(ValueError, match="missing tracked"):
        et.prepare(folder, source, p2, stack_hashes=hashes)
    (folder / "S4.fid").write_bytes(b"model")
    assert et.prepare(folder, source, p2, stack_hashes=hashes) == hashes
    with pytest.raises(ValueError, match="existing"):
        et.prepare(folder, source, p2)


def test_stack_dimensions_and_independent_fourier_crop(tmp_path):
    _, g = _source(tmp_path)
    p = _plan(g, "patches", angpix=6.4)
    assert p.xy == (40, 30) and p.patch_px == 17
    y, x = np.indices((48, 64))

    def band(u, v):
        return (
            3.5
            + np.cos(2 * np.pi * (7 * u - 5 * v))
            + 0.7 * np.sin(2 * np.pi * (8 * v - 9 * u))
        )

    image = band(x / 64, y / 48) + np.sin(2 * np.pi * (23 * x / 64 + 2 * y / 48))
    reduced = et._rescale(image.astype(np.float32), p.xy)
    v, u = np.indices(reduced.shape)
    expected = band(u / 40, v / 30)
    assert np.max(abs(reduced - expected)) < 1e-6
    assert np.max(abs(reduced - band((u + 0.5) / 40, v / 30))) > 0.5
    assert np.max(abs(reduced - band(u / 40, -v / 30))) > 1


def test_invalid_settings_and_ledger(tmp_path):
    source, g = _source(tmp_path)
    for args in (
        dict(method="patches", fiducial_size=4),
        dict(method="fiducials"),
        dict(method="patches", patch_size=0),
        dict(method="fiducials", fiducial_size=4, n_beads_target=2.5),
        dict(method="patches", min_fov=-0.2),
    ):
        with pytest.raises(ValueError):
            et.Options(**args)
    for pitch in (2, 400):
        with pytest.raises(ValueError):
            _plan(g, "patches", angpix=pitch)
    for override in (
        {"id": "v0"},
        {"acquisition": 6},
        {"source_section": 2},
        {"prior_e_A2": 0.25},
    ):
        conflict = g.views[-1].model_copy(update=override)
        with pytest.raises(ValueError):
            et.Inputs(xy=g.xy, pitch_A=4, axis_deg=11, views=(*g.views[:-1], conflict))
    with pytest.raises(ValueError, match="mask"):
        et.prepare(tmp_path / "mask", source, _plan(g, "patches", mask=True))
    with mrcfile.mmap(source, mode="r+") as f:
        f.data[[0, 2]] = f.data[[2, 0]]
    with pytest.raises(ValueError, match="plane"):
        et.prepare(tmp_path / "changed", source, _plan(g, "patches"))


def _pip(program, **params):
    return (
        f"*** Entries to program {program} ***\n"
        + "".join(f"  {key} = {value}\n" for key, value in params.items())
        + "*** End of entries ***\n"
    )


def _logs(d, p):
    # A miniature complete command chain. Projection points below have
    # residual components (0.3,0.4) px, hence a mean of 0.2 nm at 4 Å.
    done = "SUCCESSFULLY COMPLETED\nCHUNK DONE\n"
    commands = (
        ("xcorr", "prenewst", "xcorr_pt")
        if p.patches
        else ("xcorr", "prenewst", "autofidseed", "track")
    )
    batch = "Batchruntomo started on data set S4, fixture\nReached step 0\n"
    batch += "".join(
        f"Successfully finished {name}.com   in 00:01\n" for name in commands
    )
    (d / "batchruntomo.log").write_text(
        batch + "Completed dataset S4 through step 5  in 00:03\n"
    )
    generated = (
        p.directive
        + "setupset.copyarg.name = S4\nsetupset.datasetDirectory = /fixture\n"
    )
    if p.patches:
        generated += "setupset.copyarg.gold = 0.\n"
    (d / "batchDirective.adoc").write_text(generated)
    corr = dict(
        RotationAngle=11,
        TiltFile="S4.rawtlt",
        FilterRadius2=0.5,
        FilterSigma1=0.03,
        FilterSigma2=0.05,
        ExcludeCentralPeak=1,
        PixelSize=0.4,
    )
    (d / "xcorr.log").write_text(
        _pip("tiltxcorr", InputFile="S4.st", OutputFile="S4.prexf", **corr) + done
    )
    (d / "prenewst.log").write_text(
        _pip(
            "newstack",
            InputFile="S4.st",
            OutputFile="S4_preali.mrc",
            TransformFile="S4.prexg",
            BinByFactor=1,
            ImagesAreBinned=1,
            ModeToOutput=0,
            FloatDensities=2,
        )
        + done
    )
    (d / "S4.fid").write_bytes(b"tracked")
    if p.patches:
        patch = _pip(
            "tiltxcorr",
            InputFile="S4_preali.mrc",
            OutputFile="S4_pt.fid",
            **corr,
            BordersInXandY="3,2",
            IterateCorrelations=4,
            SizeOfPatchesXandY="27,27",
            OverlapOfPatchesXandY="0.8,0.8",
            PrealignmentTransformFile="S4.prexg",
            ImagesAreBinned=1,
        )
        patch += _pip(
            "imodchopconts",
            InputModel="S4_pt.fid",
            OutputModel="S4.fid",
            LengthOfPieces=-1,
            MinimumOverlap=4,
            AssignSurfaces=1,
        )
        (d / "xcorr_pt.log").write_text(
            patch
            + "Number of contours in selected objects changed from 2 to 4\n"
            + done
        )
        population = "Selected 1 of 2 full tracks, 2 of 4 track segments"
        weights = 2
    else:
        seed = _pip(
            "autofidseed",
            TrackCommandFile="track.com",
            TargetNumberOfBeads=2,
            TwoSurfaces=1,
        )
        seed += "4 candidate points\nPhase 1: total points accepted = 1\nFinal:   total points accepted = 2   -   on bottom = 1 , on top = 1\n"
        (d / "autofidseed.log").write_text(seed + done)
        track = _pip(
            "beadtrack",
            InputSeedModel="S4.seed",
            OutputModel="S4.fid",
            ImageFile="S4_preali.mrc",
            PrealignTransformFile="S4.prexg",
            ImagesAreBinned=1,
            PixelSize=0.4,
            RotationAngle=11,
            TiltFile="S4.rawtlt",
            BeadDiameter=10.50,
            RoundsOfTracking=4,
            LocalAreaTracking=1,
        )
        (d / "track.log").write_text(
            track
            + "For area    1, round  4: 2 contours, points missing =    0\n Total points missing = 0\n"
            + done
        )
        population = (
            "Option to weight whole contours is being ignored for non-patch track model"
        )
        weights = 8
    align = _pip(
        "tiltalign",
        ModelFile="S4.fid",
        ImageFile="S4_preali.mrc",
        TiltFile="S4.rawtlt",
        OutputResidualFile="S4.resid",
        OutputTransformFile="S4.tltxf",
        OutputTiltFile="S4.tlt",
        OutputXAxisTiltFile="S4.xtilt",
        UnbinnedPixelSize=0.4,
        ImagesAreBinned=1,
        RotationAngle=11,
        AngleOffset=0,
        BeamTiltOption=0,
        RotOption=0,
        TiltOption=0,
        MagOption=0,
        XStretchOption=0,
        SkewOption=0,
        XTiltOption=0,
        AxisZShift=0,
        RobustFitting=1,
        WeightWholeTracks=1,
        CrossValidate=1,
        LocalAlignments=0,
    )
    align += f"""{population}
  {weights} weights: 0 are 0, 0 are < .1, 0 are < .2, 0 ( 0.0%) are < .5
  4 views,    0 geometric variables,  2 3-D points,  8 projection points
 Residual error mean and sd:    0.2000   0.000 nm
 Residual error weighted mean:  0.2000         nm
Running 3 searches with points left out
 Global     robust leave-out error (10 pts): 0.2010 nm  weighted 0.2010 nm
"""
    align += _pip(
        "xfproduct",
        InputFile1="S4.prexg",
        InputFile2="S4.tltxf",
        OutputFile="S4_fid.xf",
    )
    (d / "align.log").write_text(align + "SUCCESSFULLY COMPLETED\n")
    (d / "S4.resid").write_text(
        "8 residuals\n" + "".join(f"21 19 {j} 0.30 -0.40\n" for j in range(4)) * 2
    )
    (d / "S4.xtilt").write_text("0\n" * 4)
    (d / "S4.prexg").write_text("1 0 0 1 0 0\n" * 4)
    c, s = math.cos(math.radians(11)), math.sin(math.radians(11))
    xf = "".join(
        f"{c:.7f} {s:.7f} {-s:.7f} {c:.7f} {i * 0.25} {i - 2}\n" for i in range(4)
    )
    for name in ("S4.xf", "S4.tltxf", "S4_fid.xf"):
        (d / name).write_text(xf)
    for name in ("S4.tlt", "S4_fid.tlt"):
        (d / name).write_text(p.rawtlt)


def _ready(folder, method):
    source, g = _source(folder)
    p = _plan(g, method, min_fov=0.5)
    stage = folder / "work"
    et.prepare(stage, source, p)
    _logs(stage, p)
    return stage, p


@pytest.mark.parametrize("method", ["patches", "fiducials"])
def test_fit_report_and_signed_projection(tmp_path, method):
    stage, p = _ready(tmp_path, method)
    direct = et.read(stage, p)
    fitted = et.Report.model_validate_json(direct.model_dump_json())
    assert direct == fitted and fitted.quality.observations == 8
    assert fitted.quality.mean_nm == pytest.approx(0.2)
    assert fitted.quality.robust_leave_out_nm == pytest.approx(0.201)
    assert [v.observations for v in fitted.quality.residuals] == [2] * 4
    if p.patches:
        assert fitted.quality.patches.selected_segments == 2
        assert fitted.quality.patches.segments == 4
        assert fitted.quality.weight_whole_tracks
    else:
        assert fitted.quality.fiducials.accepted == 2
        assert not fitted.quality.weight_whole_tracks
    rows = fitted.model.rows
    matrix = np.array([row.transform.matrix for row in rows]).reshape((-1, 2, 2))
    t = np.radians([row.angle_deg for row in rows])
    m = np.zeros((4, 2, 3))
    m[:, 0, 0], m[:, 0, 2], m[:, 1, 1] = np.cos(t), np.sin(t), 1
    tx = np.array([row.transform.shift_px for row in rows])
    origin = np.linalg.lstsq(m.reshape(-1, 3), tx.reshape(-1), rcond=None)[0]
    xyz = np.array((27.0, -40.0, 6.0))
    uv = m @ (xyz + origin * 4) - tx * 4
    expected = (np.linalg.inv(matrix) @ uv[:, :, None]).squeeze(-1)
    observed = np.array([fitted.model.project_A(v.id, tuple(xyz)) for v in rows])
    np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=0)
    assert np.max(abs(observed - (matrix @ uv[:, :, None]).squeeze(-1))) > 1
    with pytest.raises(ValueError, match="not fitted"):
        fitted.model.project_A("v1", tuple(xyz))
    # Deliberately use the uncentered native Warp map, with -Z and translation.
    row = rows[0]
    cos, sin = (
        math.cos(math.radians(row.axis_deg)),
        math.sin(math.radians(row.axis_deg)),
    )
    rot = np.array([[cos, -sin], [sin, cos]])
    offset = -4 * matrix[0].T @ tx[0]
    native = m[0] @ ((xyz - 2) * [1, 1, -1])
    result = fitted.model.warp_project_A(row.id, tuple(xyz))
    np.testing.assert_allclose(result, rot @ native + offset + 2, atol=1e-10, rtol=0)
    assert np.max(abs(result - (rot @ m[0] @ (xyz * [1, 1, -1]) + offset))) > 0.1
    assert np.max(abs(result - (rot @ m[0] @ (xyz - 2) + offset + 2))) > 1


def test_import_keeps_disabled_and_fov_equality(tmp_path):
    stage, p = _ready(tmp_path, "patches")
    report = et.read(stage, p)
    rows = {r.id: r for r in report.model.rows}
    values = []
    for i, v in enumerate(p.inputs.views):
        fov = (0.7, 0, 0.4999, 0.5, 0.9)[i]
        values.append(
            et.Imported(
                id=v.id,
                angle_deg=rows[v.id].angle_deg if v.enabled else v.angle_deg,
                axis_deg=rows[v.id].axis_deg if v.enabled else 11,
                offset_A=rows[v.id].offset_A(4) if v.enabled else (0.0, 0.0),
                prior_e_A2=v.prior_e_A2,
                enabled=fov >= 0.5,
                fov=fov,
            )
        )
    result = et.compare_import(report, tuple(values))
    assert result.fov_omissions == ("v2",) and result.enabled_ids == ("v0", "v3", "v4")
    with pytest.raises(ValueError, match="identities"):
        et.compare_import(report, tuple(reversed(values)))
    for index, edit in [
        (0, {"angle_deg": 51.23}),
        (0, {"axis_deg": -11.0}),
        (0, {"offset_A": (0.0, 0.0)}),
        (0, {"prior_e_A2": 8.0}),
        (1, {"enabled": True}),
        (3, {"enabled": False}),
    ]:
        changed = values.copy()
        changed[index] = changed[index].model_copy(update=edit)
        with pytest.raises(ValueError):
            et.compare_import(report, tuple(changed))


@pytest.mark.parametrize(
    ("file", "old", "new"),
    [
        ("batchruntomo.log", "Completed dataset", "ABORT SET"),
        ("batchruntomo.log", "Successfully finished xcorr_pt", "Aborted xcorr_pt"),
        (
            "batchDirective.adoc",
            "setupset.copyarg.pixel = 0.4",
            "setupset.copyarg.pixel = 4",
        ),
        ("xcorr_pt.log", "IterateCorrelations = 4", "IterateCorrelations = 1"),
        ("align.log", "LocalAlignments = 0", "LocalAlignments = 1"),
        ("align.log", "SUCCESSFULLY COMPLETED", ""),
        ("align.log", "Selected 1 of 2", "Selected 1 of 4"),
        ("S4.rawtlt", "-51.23", "51.23"),
        ("S4.tlt", "-51.23", "51.23"),
        ("S4.resid", "21 19 0", "21 19 4"),
        ("S4.resid", "0.30", "2.50"),
        ("S4.xf", "0.0 -2", "1.0 -2"),
        ("S4.xtilt", "0", "1"),
        ("S4.prexg", "1 0 0 1", "1 0 0 -1"),
    ],
)
def test_incomplete_or_changed_native_result(tmp_path, file, old, new):
    stage, p = _ready(tmp_path, "patches")
    path = stage / file
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    with pytest.raises(ValueError):
        et.read(stage, p)


def test_no_silent_extra_view_loss_or_local_model(tmp_path):
    stage, p = _ready(tmp_path, "fiducials")
    for file in ("S4_cutviews0.rawtlt", "S4local.xf"):
        path = stage / file
        path.write_text("1\n")
        with pytest.raises(ValueError, match="local"):
            et.read(stage, p)
        path.unlink()
    path = stage / "track.log"
    path.write_text(path.read_text().replace("10.5", "4.2"))
    with pytest.raises(ValueError, match="diameter"):
        et.read(stage, p)
