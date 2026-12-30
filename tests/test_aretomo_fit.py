"""Small native-layout fixtures for section identity, geometry and fit evidence."""

import math
import shutil

import mrcfile
import numpy as np
import pytest

from wedgetomo import aretomo_fit as fit

ANGLES = (-54, -32, -19, 0, 14, 37, 59)
RANK = (6, 5, 3, 1, 2, 4, 7)
SOURCES = (51, 13, 12, 9, 40, 27, 33)
CENTERS = ((-12, -6), (10, -7), (-7, 6), (10, 4))
MOVES = ((2, -3), (17, 18), (-5, 1), (1, 3))
RETAINED = (1, 3, 4, 5, 6, 7)
PITCH = 4.0


def _stack(file, n, xy=(48, 32), *, tilts=None):
    with mrcfile.new(file) as image:
        image.set_data(np.zeros((n, xy[1], xy[0]), np.float32))
        image.set_image_stack()
        image.voxel_size = PITCH
        if tilts is not None:
            extended = np.zeros((n, 32), dtype="<f4")
            extended[:, 0] = tilts
            image.set_extended_header(extended)


def _input(root, *, base=1):
    d = root / "input"
    d.mkdir(parents=True)
    (root / "out").mkdir()
    _stack(d / "series.mrc", 7)
    (d / "series_TLT.txt").write_text(
        "".join(f"{t} {r + base - 1} 2\n" for t, r in zip(ANGLES, RANK, strict=True))
    )
    return fit.Inputs(
        xy=(48, 32),
        pitch_A=PITCH,
        axis_deg=11.0,
        sections=tuple(
            fit.Section(
                id=f"raw{k}",
                source_section=source,
                acquisition=RANK[k] * 2 + 3,
                angle_deg=t,
                dose_e_A2=2.0,
            )
            for k, (source, t) in enumerate(zip(SOURCES, ANGLES, strict=True))
        ),
    )


def _shift(sec):
    return sec * 0.125 - 0.5, 0.75 - sec * 0.25


def _export(root, mode, axis, alpha):
    folder = root / "out/series_Imod"
    folder.mkdir()
    secs = tuple(range(1, 8)) if mode == 1 else RETAINED
    xf = []
    for sec in secs:
        if sec == 2 or mode == 3:
            xf.append("1 0 0 1 0 0")
        else:
            c, s = math.cos(math.radians(axis)), math.sin(math.radians(axis))
            u, v = _shift(sec)
            xf.append(
                f"{c:.3f} {s:.3f} {-s:.3f} {c:.3f} {-c * u - s * v:.2f} {s * u - c * v:.2f}"
            )
    (folder / "series_st.xf").write_text("\n".join(xf))
    (folder / "series_st.tlt").write_text(
        "".join(f"{ANGLES[i - 1] + alpha}\n" for i in secs)
    )
    (folder / "series_st.xtilt").write_text("0\n" * len(secs))
    (folder / "tilt.com").write_text(
        "EXCLUDELIST 2\n" if mode == 1 else "TILTFILE series_st.tlt\n"
    )
    prefix = "series" if mode == 1 else "series_st"
    (folder / "newst.com").write_text(
        "$newstack -StandardInput\n"
        f"InputFile\t{prefix}.mrc\nOutputFile\tseries_st.ali\nTransformFile\tseries_st.xf\n"
    )
    order = sorted(secs, key=lambda sec: RANK[sec - 1])
    (folder / f"{prefix}_order_list.csv").write_text(
        "ImageNumber, TiltAngle\n"
        + "".join(f"{i},{ANGLES[sec - 1] + alpha}\n" for i, sec in enumerate(order, 1))
    )
    if mode != 1:
        _stack(
            folder / "series_st.mrc",
            len(secs),
            tilts=[ANGLES[k - 1] + alpha for k in secs],
        )


def _fresh(root, *, mode=1, base=1, alpha=0.0, local=True):
    inputs = _input(root, base=base)
    n = 4 if local else 0
    out = root / "out"
    logs = out / "variant_Log"
    logs.mkdir()
    gl, lt, loc = [], [], []
    lines = [
        "# AreTomo Alignment / Priims bprmMn",
        "# RawSize = 48 32 7",
        f"# NumPatches = {n}",
        f"# DarkFrame = 1 2 {-32 + alpha:.2f}",
        f"# AlphaOffset = {alpha}",
        "# BetaOffset = 0.00",
        "# Thickness = 16",
        "# SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT",
    ]
    for i, sec in enumerate(RETAINED):
        tx, ty = _shift(sec)
        nominal = ANGLES[sec - 1]
        rank = RANK[sec - 1] + base - 1
        lines.append(f"{sec} 11.0000 1 {tx:.3f} {ty:.3f} 1 1 1 0 {nominal + alpha:.2f}")
        gl.append(f"{i} {rank} {nominal} 4 2 11 {tx:.2f} {ty:.2f}")
        if local:
            for p, ((x, y), (u, v)) in enumerate(zip(CENTERS, MOVES, strict=True)):
                rec = f"{x} {y} {u} {v} {int(p != 1)}.0"
                loc.append(f"{i} {p} {rec}")
                lt.append(f"{i} {p} {rank} {nominal} 4 {rec}")
    if local:
        lines.extend(["# Local Alignment", *loc])
        (logs / "variant_AT_LT.csv").write_text("\n".join(lt))
    (logs / "variant_AT_GL.csv").write_text("\n".join(gl))
    (out / "series.aln").write_text("\n".join(lines) + "\n")
    bad = 0.25 if local else 0.0
    maximum = max(math.hypot(*_shift(sec)) for sec in RETAINED)
    (out / "TiltSeries_Metrics.csv").write_text(
        "Tilt_Series,Thickness(Pix),Tilt_Axis,Global_Shift(Pix),Bad_Patch_Low,Bad_Patch_All,"
        "Defocus(A),ExtPhase(Deg),CTF_Res(A),CTF_Score,DF_Hand,Pix_Size(A),Cs(nm),Kv,Alpha0,Beta0\n"
        f"series.mrc,16,11,{maximum:.2f},{bad},{bad},0,0,0,0,1,4,2.7,0,0,0\n"
    )
    if mode:
        _export(root, mode, 11, alpha)
    matching = (
        "# Projection matching measurements\n# tilt angle   x shift   y shift\n"
        + "".join(f"{t + alpha} 1.25 -2.5\n" for t in (14, -19, 37, -54, 59))
        + "\n"
    )
    markers = (
        "".join(
            f"Align patch at ({x}, {y}), {3 - i} patches left\n" + matching
            for i, (x, y) in enumerate(CENTERS)
        )
        + "Fit local motion.\nRefine tilt aixs and z: 11.00  2.50000e-02\n"
        if local
        else ""
    )
    stdout = (
        f"-Cmd 1\n-OutImod {mode}\n-TiltAxis 11 -1\n-AtPatch {'2 2' if local else '0 0'}\n"
        "-Wbp 1\n-ReconRange -40 40\nGPU 0: removed dark frames of series 0\n"
        "Remove image 1 at -32.00 deg \n\nError: 1.5\nBest tilt axis:  17, Score: 0.712\n"
        "Sample edges: 6 22\n" + matching + markers
    )
    return inputs, dict(stem="series", stdout=stdout, cmd=1, out_imod=mode)


def _reuse(root, source, cmd):
    (root / "out").mkdir(parents=True)
    shutil.copytree(source / "input", root / "input")
    shutil.copyfile(source / "out/series.aln", root / "input/series.aln")
    stdout = (
        f"-Cmd {cmd}\n-Wbp 0\n-ReconRange -18 34\n"
        "GPU 0: removed dark frames of series 0\nRemove image 1 at -32.00 deg \n"
    )
    return dict(stem="series", stdout=stdout, cmd=cmd, out_imod=0)


@pytest.mark.parametrize("mode,base", [(1, 1), (2, 0), (3, 1), (0, 0)])
def test_export_reload_and_local_truth(tmp_path, mode, base):
    inputs, opts = _fresh(tmp_path, mode=mode, base=base, alpha=0.5)
    before = fit.read(tmp_path, inputs, **opts)
    report = fit.Report.model_validate_json(before.model_dump_json())
    assert report == before
    model = report.model
    assert model.secs == report.selection_secs == RETAINED
    assert model.excluded_secs == (2,) and model.dark[0].index == 1
    assert model.rank_base == base
    assert model.view(3).rank == base + 2 and model.view(3).compact == 1
    assert model.inputs.sections[2].source_section == 12
    assert model.num_patches == 4 and len(model.rows) == 6
    assert report.qc.bad_low_fraction == 0.25 and report.qc.bad_all_fraction == 0.25
    assert all(obs.reliable_patches == 3 for obs in report.qc.observations)
    assert report.qc.projection_passes[0][0].compact == 3
    assert report.qc.projection_patches == (None, 0, 1, 2, 3)
    assert report.qc.refinements[0].max_delta_z_px == 0.025
    assert report.primary == "WBP"
    assert report.initial_backprojection_secs == RETAINED and report.sart_secs == ()
    assert report.qc.axis_scores[0].candidate_line == 17
    assert report.qc.reported_edges_px == (6, 22)
    if mode:
        ex = report.export
        assert ex.mode == mode and ex.order_consistent
        assert ex.detector_source == ("original", "preprocessed", "aligned")[mode - 1]
        assert ex.newstack_input == ("series.mrc" if mode == 1 else "series_st.mrc")
        assert ex.newstack_transform == "series_st.xf"
        assert ex.local_applied == (mode == 3)
        assert ex.order_secs == (
            (4, 5, 3, 6, 2, 1, 7) if mode == 1 else (4, 5, 3, 6, 1, 7)
        )
        assert ex.max_shift_error_px <= 0.007 and ex.max_matrix_error <= 0.0006
    else:
        assert report.export is None
    with pytest.raises(ValueError, match="excluded"):
        fit.project_A(report, 2, (1, 2, 3))
    # An independent matrix solution from the designed angles and detector shifts.
    a = np.deg2rad([ANGLES[k - 1] + 0.5 for k in RETAINED])
    design = np.zeros((12, 3))
    design[::2, 0] = np.cos(a)
    design[1::2, 1] = 1
    design[::2, 2] = np.sin(a)
    c, s = math.cos(math.radians(11)), math.sin(math.radians(11))
    rot = np.array([[c, -s], [s, c]])
    offsets = np.array([_shift(k) for k in RETAINED])
    rhs = -(offsets @ rot).ravel()
    g = np.linalg.solve(design.T @ design, design.T @ rhs)
    assert np.max(abs(g - model.gauge_px)) < 1e-9
    xyz = np.array([3.5, 1.25, 6.25])
    pos = rot @ (design[2:4] @ (xyz + g))
    w = np.exp(-100 * np.sum(((np.array(CENTERS) - pos) / (48, 32)) ** 2, axis=1))
    w[1] = 0
    truth = pos + offsets[1] + w @ MOVES / w.sum()
    np.testing.assert_allclose(
        fit.project_A(report, 3, tuple(xyz * PITCH)), truth * PITCH, atol=1e-9, rtol=0
    )


def test_native_raster_and_bad_fallback(tmp_path):
    inputs, opts = _fresh(tmp_path, local=False)
    report = fit.read(tmp_path, inputs, **opts)
    # SEC 4 shifts by (0, -0.25). Rotating (0.5, -0.5) gives (0.586, -0.395).
    assert fit.sample_index(report, 4, (24, 16)) == (24, 16)
    assert fit.sample_index(report, 4, (24, 15)) == (25, 15)
    assert fit.sample_index(report, 4, (47, 31)) is None
    with pytest.raises(ValueError, match="aperture"):
        report.model.sample_index(4, (48, 0))
    bad = fit.Patch(index=0, center_px=(0.0, 0.0), shift_px=(99.0, -5.0), good=0.0)
    row = fit.View(
        sec=1,
        compact=0,
        rank=1,
        angle_deg=0.0,
        axis_deg=0.0,
        shift_px=(0.0, 0.0),
        patches=(bad,),
    )
    assert row.raw_px((48, 32), (4.25, -1.0)) == (4.25, -1.0)


def test_clean_reuse_selection_and_rotation(tmp_path):
    root = tmp_path / "fresh"
    inputs, opts = _fresh(root)
    report = fit.read(root, inputs, **opts)
    copy = fit.Report.model_validate_json(report.model_dump_json())
    other = tmp_path / "copy"
    args = _reuse(other, root, 2)
    reused = fit.read(other, inputs, prior=copy, recon_range=(-18.0, 34.0), **args)
    assert (
        reused.operation == "reuse"
        and reused.model == report.model
        and reused.qc is None
    )
    assert reused.selection_secs == reused.initial_backprojection_secs == RETAINED
    assert reused.sart_secs == (3, 4, 5, 6)
    assert reused.primary == "SART"
    assert reused.model.excluded_secs == (2,)
    with pytest.raises(ValueError, match="range"):
        fit.read(other, inputs, prior=copy, recon_range=(-16.0, 34.0), **args)
    with pytest.raises(ValueError, match="original fit"):
        fit.read(other, inputs, **args)
    other = tmp_path / "rotate"
    args = _reuse(other, root, 4)
    raw = (other / "input/series.aln").read_text()
    (other / "out/series.aln").write_text(raw.replace("11.0000", "-169.0000"))
    rotated = fit.read(other, inputs, prior=copy, **args)
    assert rotated.operation == "rotate" and rotated.model.view(3).axis_deg == -169
    assert rotated.model.view(3).patches == report.model.view(3).patches
    np.testing.assert_allclose(
        rotated.model.gauge_px, -np.asarray(copy.model.gauge_px), atol=1e-9, rtol=0
    )
    for sec in RETAINED:
        np.testing.assert_allclose(
            rotated.model.project_A(sec, (-12.5, 9.75, -4.0)),
            report.model.project_A(sec, (12.5, -9.75, 4.0)),
            atol=PITCH * 1e-9,
            rtol=0,
        )
    (other / "out/series.aln").write_text(raw)
    with pytest.raises(ValueError, match="rotation"):
        fit.read(other, inputs, prior=copy, **args)
    other = tmp_path / "optics"
    args = _reuse(other, root, 3)
    args["stdout"] = "-Cmd 3\n"
    optics = fit.read(other, inputs, prior=copy, **args)
    assert (
        optics.operation == "optics"
        and optics.primary is None
        and optics.sart_secs == optics.initial_backprojection_secs == ()
        and optics.selection_secs == ()
        and optics.model == copy.model
    )


@pytest.mark.parametrize(
    "name,old,new,reason",
    [
        ("input/series_TLT.txt", "-54 6 2", "54 6 2", "tilt"),
        ("input/series_TLT.txt", "-54 6 2", "-54 5 2", "acquisition"),
        ("input/series_TLT.txt", "-54 6 2", "-54 6 4", "dose"),
        ("out/series.aln", "48 32 7", "32 48 7", "shape"),
        ("out/series.aln", "1 2 -32.00", "2 2 -32.00", "dark frame index"),
        ("out/series.aln", "1 2 -32.00", "1 2 32.00", "native tilt"),
        ("out/series.aln", "3 11.0000", "2 11.0000", "partition"),
        ("out/series.aln", "3 11.0000", "1 11.0000", "partition"),
        ("out/series.aln", "11.0000 1 -0.375", "11.0000 2 -0.375", "coefficients"),
        ("out/series.aln", "-0.375", "nan", "numeric"),
        ("out/series.aln", "0 1 10 -7", "0 0 10 -7", "duplicate"),
        ("out/series.aln", "0 1 10 -7", "6 1 10 -7", "invalid local"),
        ("out/series.aln", "17 18 0.0", "17 18 0.5", "validity"),
        ("out/series.aln", "NumPatches = 4", "NumPatches = 5", "local table"),
        (
            "out/variant_Log/variant_AT_GL.csv",
            "0 6 -54",
            "0 5 -54",
            "global trajectory",
        ),
        (
            "out/variant_Log/variant_AT_LT.csv",
            "1 1 3 -19",
            "1 1 3 -32",
            "local trajectory",
        ),
        ("out/variant_Log/variant_AT_LT.csv", "2 1 1 0", "2 0 1 0", "local trajectory"),
        ("out/TiltSeries_Metrics.csv", "16,11,", "17,11,", "metrics"),
        ("out/series_Imod/newst.com", "series_st.xf", "other_st.xf", "newst.com"),
        ("out/series_Imod/newst.com", "series.mrc", "series_st.mrc", "newst.com"),
        ("out/TiltSeries_Metrics.csv", "0.25,0.25", "0.25,0.20", "metrics"),
        ("out/series_Imod/series_st.xf", "0.982 0.191", "0.982 -0.191", "XF"),
        ("out/series_Imod/series_st.tlt", "-32.0", "32.0", "signed export"),
        ("out/series_Imod/series_st.xtilt", "0\n", "1\n", "signed export"),
        ("out/series_Imod/series_order_list.csv", "1,0.0", "1,14.0", "acquisition"),
        ("out/series_Imod/tilt.com", "EXCLUDELIST 2", "EXCLUDELIST 1", "excludes"),
    ],
)
def test_reject_inconsistent_native_tables(tmp_path, name, old, new, reason):
    inputs, opts = _fresh(tmp_path)
    path = tmp_path / name
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match=reason):
        fit.read(tmp_path, inputs, **opts)


def test_dark_removed_chronology_and_bad_local_counts(tmp_path):
    inputs, opts = _fresh(tmp_path, mode=3)
    order = tmp_path / "out/series_Imod/series_st_order_list.csv"
    good = order.read_text()
    # The first K full-list entries differ from the acquisition list of K survivors.
    order.write_text(good.replace("5,-54.0\n6,59.0", "5,-32.0\n6,-54.0"))
    with pytest.raises(ValueError, match="acquisition"):
        fit.read(tmp_path, inputs, **opts)
    order.write_text(good)
    path = tmp_path / "out/variant_Log/variant_AT_LT.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="incomplete local"):
        fit.read(tmp_path, inputs, **opts)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        fit.read(tmp_path, inputs, **opts)


@pytest.mark.parametrize(
    "old,new,reason",
    [
        ("-TiltAxis 11", "-TiltAxis -11", "fixed"),
        ("-AtPatch 2 2", "-AtPatch 0 0", "local"),
        ("aixs and z: 11.00", "aixs and z: 10.00", "refinement"),
        ("Remove image 1", "Remove image 2", "dark selection"),
        ("-19.0 1.25", "-54.0 1.25", "projection matching pass"),
        ("14.0 1.25 -2.5\n", "", "incomplete projection"),
        ("# Projection matching measurements", "no fit", "projection matching"),
    ],
)
def test_reject_mixed_transcripts(tmp_path, old, new, reason):
    inputs, opts = _fresh(tmp_path)
    assert old in opts["stdout"]
    opts["stdout"] = opts["stdout"].replace(old, new)
    with pytest.raises(ValueError, match=reason):
        fit.read(tmp_path, inputs, **opts)


def test_reuse_refuses_stale_or_refitted_products(tmp_path):
    d = tmp_path / "original"
    inputs, opts = _fresh(d)
    prior = fit.read(d, inputs, **opts)
    other = tmp_path / "copy"
    args = _reuse(other, d, 2)
    with pytest.raises(ValueError, match="new fit"):
        fit.read(
            other,
            inputs,
            prior=prior,
            **(args | {"stdout": args["stdout"] + "Pre-align tilt series"}),
        )
    path = other / "out/series.aln"
    path.write_text("stale output")
    with pytest.raises(ValueError, match="unexpected new ALN"):
        fit.read(other, inputs, prior=prior, **args)
    path.unlink()
    path = other / "input/series.aln"
    path.write_text(path.read_text().split("# Local Alignment")[0])
    with pytest.raises(ValueError, match="reloaded alignment"):
        fit.read(other, inputs, prior=prior, **args)


def test_reload_fails_on_lost_local_row_or_changed_origin(tmp_path):
    inputs, opts = _fresh(tmp_path)
    raw = fit.read(tmp_path, inputs, **opts).model_dump_json()
    import json

    for field in ("patches", "gauge"):
        data = json.loads(raw)
        if field == "patches":
            data["model"]["rows"][1]["patches"].pop()
        else:
            data["model"]["gauge_px"][2] += 1
        with pytest.raises(ValueError, match="patch index|origin"):
            fit.Report.model_validate_json(json.dumps(data))


def test_movie_retains_mdoc_and_written_rank_bases(tmp_path):
    inputs, opts = _fresh(tmp_path)
    (tmp_path / "input/series.mrc").rename(tmp_path / "out/series.mrc")
    (tmp_path / "input/series_TLT.txt").rename(tmp_path / "out/series_TLT.txt")
    (tmp_path / "input/series.mdoc").write_text(
        "".join(f"[ZValue = {i}]\n" for i in range(7))
    )
    opts.update(cmd=0, stdout=opts["stdout"].replace("-Cmd 1", "-Cmd 0"))
    for column, kind in ((1, "GL"), (2, "LT")):
        f = tmp_path / f"out/variant_Log/variant_AT_{kind}.csv"
        lines = []
        for line in f.read_text().splitlines():
            values = line.split()
            values[column] = str(int(values[column]) - 1)
            lines.append(" ".join(values))
        f.write_text("\n".join(lines))
    report = fit.read(tmp_path, inputs, **opts)
    assert report.model.rank_base == 1 and report.qc.rank_base == 0
    assert report.model.view(1).rank == 6 and report.qc.observations[0].rank == 5
    assert fit.Report.model_validate_json(report.model_dump_json()) == report
    (tmp_path / "input/series.mdoc").write_text("[ZValue = 0]\n" * 7)
    with pytest.raises(ValueError, match="MDOC rank"):
        fit.read(tmp_path, inputs, **opts)


@pytest.mark.parametrize("mode", (2, 3))
def test_exported_raster_order_checked_per_compact_row(tmp_path, mode):
    inputs, opts = _fresh(tmp_path, mode=mode)
    file = tmp_path / "out/series_Imod/series_st.mrc"
    with file.open("r+b") as stream:
        stream.seek(1024 + 128)
        stream.write(np.array([ANGLES[1]], dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="section order in exported stack"):
        fit.read(tmp_path, inputs, **opts)


def test_local_fit_needs_per_patch_observations(tmp_path):
    inputs, opts = _fresh(tmp_path)
    beginning, last = opts["stdout"].rsplit("# Projection matching measurements", 1)
    opts["stdout"] = (
        beginning + "Fit local motion." + last.split("Fit local motion.", 1)[1]
    )
    with pytest.raises(ValueError, match="pass missing"):
        fit.read(tmp_path, inputs, **opts)


def test_preserve_true_exposure_despite_printed_rounding(tmp_path):
    inputs, opts = _fresh(tmp_path, local=False)
    replaced = tuple(v.model_copy(update={"dose_e_A2": 1.375}) for v in inputs.sections)
    inputs = inputs.model_copy(update={"sections": replaced})
    ledger = tmp_path / "input/series_TLT.txt"
    ledger.write_text(ledger.read_text().replace(" 2\n", " 1.38\n"))
    log = tmp_path / "out/variant_Log/variant_AT_GL.csv"
    log.write_text(log.read_text().replace(" 4 2 11 ", " 4 1.38 11 "))
    report = fit.read(tmp_path, inputs, **opts)
    assert report.model.inputs.sections[0].dose_e_A2 == 1.375
    assert report.qc.observations[0].dose_e_A2 == 1.38
    ledger.write_text(ledger.read_text().replace("1.38", "1.39"))
    with pytest.raises(ValueError, match="dose"):
        fit.read(tmp_path, inputs, **opts)


def test_sart_initial_view_set_and_float32_endpoints(tmp_path):
    inputs, opts = _fresh(tmp_path)
    # A single-precision tie at -9.5 degrees keeps the first retained row.
    opts["stdout"] = opts["stdout"].replace("-40 40", "-9.50 25.50")
    opts["stdout"] += "GPU 0: start SART reconstruction...\n"
    secondary = fit.read(tmp_path, inputs, recon_range=(-9.4999999, 25.5), **opts)
    assert secondary.primary == "WBP"
    assert secondary.selection_secs == secondary.initial_backprojection_secs == RETAINED
    assert secondary.sart_secs == (3, 4, 5)
    opts["stdout"] = opts["stdout"].replace("-Wbp 1", "-Wbp 0")
    primary = fit.read(tmp_path, inputs, recon_range=(-9.4999999, 25.5), **opts)
    assert primary.primary == "SART"
    assert primary.sart_secs == secondary.sart_secs
    assert primary.initial_backprojection_secs == RETAINED
    assert fit.Report.model_validate_json(primary.model_dump_json()) == primary
    opts["stdout"] = opts["stdout"].replace("-9.50 25.50", "-1 1")
    with pytest.raises(ValueError, match="empty SART"):
        fit.read(tmp_path, inputs, **opts)


def test_fresh_sart_uses_unrounded_tilts_reuse_uses_printed_aln(tmp_path):
    d = tmp_path / "original"
    inputs, opts = _fresh(d)
    fields = list(inputs.sections)
    fields[2] = fields[2].model_copy(update={"angle_deg": -19.004})
    inputs = inputs.model_copy(update={"sections": tuple(fields)})
    file = d / "input/series_TLT.txt"
    file.write_text(file.read_text().replace("-19 ", "-19.004 "))
    opts["stdout"] = (
        opts["stdout"].replace("-Wbp 1", "-Wbp 0").replace("-40 40", "-9.50 25.50")
    )
    primary = fit.read(d, inputs, **opts)
    assert primary.sart_secs == (4, 5)
    other = tmp_path / "reuse"
    opts = _reuse(other, d, 2)
    opts["stdout"] = opts["stdout"].replace("-18 34", "-9.50 25.50")
    repeated = fit.read(other, inputs, prior=primary, **opts)
    assert repeated.sart_secs == (3, 4, 5)
    assert repeated.model == primary.model
