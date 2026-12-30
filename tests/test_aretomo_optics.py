"""Small source-format examples independent of the device and native installation."""

from pathlib import Path

import mrcfile
import numpy as np
import pytest

from wedgetomo.aretomo_optics import Movie, Report, read


def _job(root: Path, cmd=1, correction=0, *, prior=None, disabled=False):
    out = root / "out"
    out.mkdir(parents=True)
    source = root / "input"
    source.mkdir()
    angles = (-10.0, 0.0, 10.0)
    sections = (1, 2, 3)
    fitted = cmd in (0, 1, 3) and not disabled
    hand = 1 if cmd in (3, 4) else -1
    kv = 0 if disabled else 300
    echo = (
        f"-Cmd {cmd}\n-kV {kv}\n-PixSize 4.00\n-Cs 2.70\n-AmpContrast 0.07\n"
        f"-CorrCTF {correction} 15\n"
    )
    if disabled:
        echo += "Skip CTF estimation. Need the following parameters.\n"
    ops = []
    movies = ()
    if cmd == 0:
        ops += ["ProcessMovies"]
        echo += "-McPatch 1 1\n-FmRef 2\n-FmInt 1\n-SplitSum 1\n-FmDose 0.12500\n"
        echo += "-Gain input/gain.mrc\n-RotGain 0\n-FlipGain 1\n-InvGain 0\nGain reference has been loaded.\n"
        logs = out / "movie_Log"
        logs.mkdir()
        traces = []
        for z, a in enumerate((0, -10, 10)):
            echo += f"GPU 0: Motion correct m{z}.tif\n"
            echo += "TIFF file size & mode: 512 512 2 6\nRendered size & mode:  512 512 2 6\n"
            echo += "...... Frame (  1) shift: 0.000 0.000\n...... Frame (  2) shift: 1.000 -2.000\n"
            traces += [f"0 {z} {a} 4 0 0", f"1 {z} {a} 4 1 -2"]
        (logs / "movie_MC_GL.csv").write_text("\n".join(traces) + "\n")
        (out / "sample_TLT.txt").write_text("-10 2 0.25\n0 1 0.25\n10 3 0.25\n")
        movies = tuple(
            Movie(
                name=f"m{z}.tif",
                acquisition=z + 1,
                mdoc_z=z,
                frames=2,
                dose_per_frame=0.125,
                prior_e_A2=0.25 * z,
            )
            for z in (1, 0, 2)
        )
    if fitted:
        ops += ["CTFestInit", "CTFestRefine"]
    if correction:
        ops += ["CorrectCTF"]
        echo += "GPU 0 local CTF correction: started ...\nGPU 0 local CTF correction: done\n"
    if cmd != 3:
        ops += ["TomoRecon"]
    stamps = "Tilt_Series,GPU,Operation,Time(s)\n"
    for i, op in enumerate(ops):
        stamps += f"sample, 0, {op}:Start, {i}\nsample, 0, {op}:End, {i + 1}\n"
    (out / "TiltSeries_TimeStamp.csv").write_text(
        stamps + "sample, 0, ProcessExit, 10\n"
    )
    if cmd in (0, 1):
        header = (
            "Tilt_Series,Defocus(A),ExtPhase(Deg),CTF_Res(A),CTF_Score,DF_Hand,"
            "Pix_Size(A),Cs(nm),Kv,Alpha0,Beta0\n"
        )
        metrics = "0,0,0,0" if disabled else "21020,0,10.21,0.0512"
        (out / "TiltSeries_Metrics.csv").write_text(
            header + f"sample.mrc,{metrics},1,4.00,2.7,{kv},1.3,-0.8\n"
        )

    def fit_table(h):
        return "# Columns: optical parameters\n" + "".join(
            f" {i} {23500 + 10 * i} {18500 + 10 * i} 45 0 0.0512 10.2125 {h}\n"
            for i in sections
        )

    if cmd in (2, 4):
        (source / "sample_CTF.txt").write_text(fit_table(-1))
    if fitted or cmd == 4:
        (out / "sample_CTF.txt").write_text(fit_table(hand))
    if fitted:
        display = "GPU 0: Estimated CTFs\n#index tilt\n"
        imod = "1  0  0.0  0.0  0.0  3\n"
        for i, a in zip(sections, angles, strict=True):
            display += (
                f"  {i} {a} {18500 + 10 * i} {23500 + 10 * i} 45 0 10.21 0.05122 -1\n"
            )
            imod += f"{i} {i} {a} {a} {1850 + i} {2350 + i} 45\n"
        echo += (
            display
            + "\nDefocus handedness (GPU 0): 1 score: 0.08; -1 score: 0.15\n"
            + display
            + "\nGPU 0: CTF refined tilt offsets\n   tilt and beta offsets: 1.25 -0.76\n"
        )
        (out / "sample_CTF_Imod.txt").write_text(imod)
        with mrcfile.new(out / "sample_CTF.mrc") as m:
            m.set_data(np.arange(48, dtype="f4").reshape(3, 4, 4))
    return dict(
        folder=root,
        stem="sample",
        stdout=echo,
        cmd=cmd,
        pitch_A=4.0,
        voltage_kv=300,
        cs_mm=2.7,
        amplitude=0.07,
        angles=angles,
        sections=sections,
        retained=(1, 3),
        prior=prior,
        movies=movies,
        frame_ref=2,
        correction=correction,
        disabled=disabled,
    )


def test_original_sections_and_reloaded_fit(tmp_path):
    report = read(**_job(tmp_path))
    assert Report.model_validate_json(report.model_dump_json()) == report
    assert report.mode == "estimated"
    assert report.model.selected == (report.model.fit[0], report.model.fit[2])
    assert report.model.fit[1].mean_A == 21020
    assert report.model.fit[1].anisotropy_A == pytest.approx((0, 2500))
    assert report.model.fit[1].hand == -1 and report.qc.metrics_hand == 1
    assert report.qc.zero_section == 2 and report.qc.spectrum_range[-1] == (32, 47)
    assert report.qc.hand_scores == (0.08, 0.15)
    assert report.qc.offsets_deg == (1.25, -0.76)


def test_bypass_and_unexpected_products(tmp_path):
    config = _job(tmp_path, disabled=True)
    report = read(**config)
    assert report.mode == "disabled" and report.model.voltage_kv == 300
    assert report.model.fit == report.model.selected == ()
    (tmp_path / "out/sample_CTF.txt").write_text("old fit")
    with pytest.raises(ValueError, match="unexpected CTF"):
        read(**config)


@pytest.mark.parametrize(
    ("path", "old", "bad"),
    [
        ("sample_CTF.txt", " 2 23520", " 1 23520"),
        ("sample_CTF.txt", " 3 23530 18530", " 3 18530 23530"),
        ("sample_CTF.txt", " 3 23530 18530", " 3 nan 18530"),
        ("sample_CTF.txt", "23520 18520", "23525 18525"),
        ("sample_CTF_Imod.txt", "-10.0 -10.0", "10 10"),
        ("sample_CTF_Imod.txt", "1851 2351", "18510 23510"),
        ("TiltSeries_Metrics.csv", "21020", "21030"),
        ("TiltSeries_TimeStamp.csv", "CTFestInit:End", "CTFestInit:Start"),
    ],
)
def test_wrong_fit_associations(tmp_path, path, old, bad):
    settings = _job(tmp_path)
    text = tmp_path / "out" / path
    data = text.read_text()
    assert old in data
    text.write_text(data.replace(old, bad, 1))
    with pytest.raises(ValueError):
        read(**settings)


def test_missing_diagnostics(tmp_path):
    settings = _job(tmp_path)
    p = tmp_path / "out/sample_CTF.mrc"
    with mrcfile.open(p, mode="r+") as m:
        m.data[1] = 0
    with pytest.raises(ValueError, match="degenerate"):
        read(**settings)
    p.unlink()
    with pytest.raises(FileNotFoundError):
        read(**settings)


def test_reuse_requires_exact_input_no_new_fit(tmp_path):
    prior = read(**_job(tmp_path / "fit"))
    config = _job(tmp_path / "reuse", 2, 1, prior=prior)
    result = read(**config)
    assert result.model.fit == prior.model.fit and result.mode == "reuse-input"
    assert result.qc.spectrum_range == ()
    with pytest.raises(ValueError, match="activity"):
        read(**{**config, "stdout": config["stdout"] + "GPU 0: Estimated CTFs\n"})
    with pytest.raises(ValueError, match="selection"):
        read(**{**config, "retained": (1, 2, 3)})
    with pytest.raises(ValueError, match="calibration"):
        read(**{**config, "cs_mm": 2.2})
    path = tmp_path / "reuse/input/sample_CTF.txt"
    path.write_text(path.read_text().replace("23520", "23521"))
    with pytest.raises(ValueError, match="changed input CTF"):
        read(**config)


def test_movie_parity_reference_and_followups(tmp_path):
    report = read(**_job(tmp_path / "fit", 0))
    motion = report.motion[0]
    assert motion.movie.acquisition == 2 and motion.movie.prior_e_A2 == 0.25
    assert motion.native_from_first_px == ((0, 0), (1, -2))
    assert motion.tiff_from_reference_px == ((1, 2), (0, 0))
    for i, name in [(3, "reestimated"), (4, "rotated")]:
        r = read(**_job(tmp_path / str(i), i, prior=report))
        assert r.mode == name and all(t.hand == 1 for t in r.model.fit)
        assert r.model.retained == report.model.retained


def test_displacement_in_staged_and_original_tiff_after_reload(tmp_path):
    report = read(**_job(tmp_path, 0))
    loaded = Report.model_validate_json(report.model_dump_json())
    for motion in loaded.motion:
        assert motion.tiff_from_reference_px == ((1, 2), (0, 0))
        convert = motion.source_from_reference_px
        assert convert(rows_reversed_in_staging=True) == ((1, -2), (0, 0))
        assert convert(rows_reversed_in_staging=False) == ((1, 2), (0, 0))
        with pytest.raises(ValueError, match="TIFF row orientation"):
            convert(rows_reversed_in_staging="False")


@pytest.mark.parametrize(
    ("file", "good", "bad"),
    [
        ("sample_TLT.txt", "-10 2 0.25", "-10 1 0.25"),
        ("sample_TLT.txt", "10 3 0.25", "10 3 0.5"),
        ("movie_Log/movie_MC_GL.csv", "1 1 -10", "0 1 -10"),
        ("movie_Log/movie_MC_GL.csv", "0 2 10", "0 2 -10"),
    ],
)
def test_movie_identity(tmp_path, file, good, bad):
    cfg = _job(tmp_path, 0)
    p = tmp_path / "out" / file
    data = p.read_text()
    assert good in data
    p.write_text(data.replace(good, bad))
    with pytest.raises(ValueError):
        read(**cfg)


def test_detector_only_and_estimation_without_prior_table(tmp_path):
    parent = read(**_job(tmp_path / "detector", 0, disabled=True))
    assert parent.model.fit == () and len(parent.motion) == 3
    refit = read(**_job(tmp_path / "optics", 3, prior=parent))
    assert refit.mode == "reestimated" and len(refit.model.fit) == 3
    with pytest.raises(ValueError):
        read(**_job(tmp_path / "reuse", 2, prior=parent))


def test_independent_print_conversions(tmp_path):
    config = _job(tmp_path)
    table = tmp_path / "out/sample_CTF.txt"
    table.write_text(table.read_text().replace("23510", "659320.44"))
    config["stdout"] = config["stdout"].replace("23510", "659320.44")
    partner = tmp_path / "out/sample_CTF_Imod.txt"
    partner.write_text(partner.read_text().replace("2351", "65932.05"))
    assert read(**config).model.fit[0].maximum_A == 659320.44
    partner.write_text(partner.read_text().replace("65932.05", "65932.04"))
    with pytest.raises(ValueError, match="maximum defocus"):
        read(**config)


@pytest.mark.parametrize(
    ("old", "bad"),
    [
        ("Gain reference has been loaded.", ""),
        ("Rendered size & mode:  512 512 2 6", "Rendered size & mode:  512 512 1 6"),
        ("(  2) shift: 1.000 -2.000", "(  2) shift: 1.000 2.000"),
        ("Motion correct m1.tif", "Motion correct m0.tif"),
        ("-FmRef 2", "-FmRef 1"),
        ("-FmDose 0.12500", "-FmDose 0.25000"),
    ],
)
def test_detector_omissions_and_motion_conflicts(tmp_path, old, bad):
    cfg = _job(tmp_path, 0, disabled=True)
    assert old in cfg["stdout"]
    cfg["stdout"] = cfg["stdout"].replace(old, bad, 1)
    with pytest.raises(ValueError):
        read(**cfg)


def test_detector_settings_and_corrected_log_sign(tmp_path):
    cfg = _job(tmp_path, 0, disabled=True)
    report = read(**cfg)
    assert report.detector.gain == "gain.mrc" and report.detector.flip == 1
    assert report.detector.xy == (512, 512)
    assert report.motion[0].displayed_from_first_px == ((0, 0), (1, -2))
    assert report.motion[0].tiff_from_reference_px[0] == (1, 2)
    assert Report.model_validate_json(report.model_dump_json()) == report


def _local(config):
    config["stdout"] = config["stdout"].replace("McPatch 1 1", "McPatch 2 2")
    config["stdout"] += "Patch based alignment\n" * 3
    path = config["folder"] / "out/movie_Log/movie_MC_LO.csv"
    lines = []
    for z, angle in enumerate((0, -10, 10)):
        for p in range(4):
            x, y = (128 + (p % 2) * 256, 128 + (p // 2) * 256)
            for frame in (0, 1):
                lines.append(
                    f"{z} {angle} 4 {p} {frame} {x} {y} {-frame * 0.12} {p * 0.03}"
                )
    path.write_text("\n".join(lines) + "\n")
    return path


def test_local_motion_identity_and_reload(tmp_path):
    cfg = _job(tmp_path, 0, disabled=True)
    _local(cfg)
    result = read(**cfg)
    assert result.detector.patch_grid == (2, 2)
    assert len(result.motion) == 3
    patch = result.motion[0].patches[-1]
    assert (patch.patch, patch.center_px, patch.valid) == (3, (384, 384), None)
    assert patch.corrections_px == ((0.0, 0.09), (-0.12, 0.09))
    assert Report.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    ("index", "value"),
    [(0, 99), (1, 10), (2, 8), (3, 4), (4, 0), (5, 127), (6, 999), (7, "nan")],
)
def test_reject_bad_patch_observations(tmp_path, index, value):
    cfg = _job(tmp_path, 0, disabled=True)
    path = _local(cfg)
    lines = path.read_text().splitlines()
    row = lines[1].split()
    row[index] = str(value)
    lines[1] = " ".join(row)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        read(**cfg)


def test_missing_patch_frames(tmp_path):
    cfg = _job(tmp_path, 0, disabled=True)
    path = _local(cfg)
    lines = path.read_text().splitlines()
    for n in (1, 2):
        path.write_text("\n".join(lines[:-n]))
        with pytest.raises(ValueError, match="patch"):
            read(**cfg)


@pytest.mark.parametrize(
    ("old", "bad"),
    [
        ("CorrectCTF:Start", "SkippedCTF:Start"),
        ("CorrectCTF:End", "CorrectCTF:Start"),
        ("TomoRecon:End", "TomoAlignRefine:End"),
    ],
)
def test_correction_needs_fresh_activity_without_refitting(tmp_path, old, bad):
    prior = read(**_job(tmp_path / "fit"))
    cfg = _job(tmp_path / "reuse", 2, 1, prior=prior)
    stamp = tmp_path / "reuse/out/TiltSeries_TimeStamp.csv"
    text = stamp.read_text()
    assert old in text
    stamp.write_text(text.replace(old, bad))
    with pytest.raises(ValueError):
        read(**cfg)


@pytest.mark.parametrize(
    "activity",
    [
        "",
        "GPU 0 local CTF correction: started ...\n",
        "GPU 0 local CTF correction: done\n",
        "GPU 0 local CTF correction: started ...\n"
        "Warning (GPU 0): pixel size is not given, CTF correction is skipped.\n"
        "GPU 0 local CTF correction: done\n",
    ],
)
def test_correction_timing_alone_is_insufficient(tmp_path, activity):
    prior = read(**_job(tmp_path / "fit"))
    cfg = _job(tmp_path / "reuse", 2, 1, prior=prior)
    cfg["stdout"] = cfg["stdout"].split("GPU 0 local CTF")[0] + activity
    with pytest.raises(ValueError, match="local CTF correction"):
        read(**cfg)


def test_phase_sidecar_requires_actual_tilts(tmp_path):
    # The nonzero phase branch of CSaveCtfResults.cpp uses DfMin as tilt.
    # Preserve no association when the original angle cannot be established.
    cfg = _job(tmp_path)
    txt = tmp_path / "out/sample_CTF.txt"
    txt.write_text(txt.read_text().replace("45 0 0.0512", "45 0.1745 0.0512"))
    cfg["stdout"] = cfg["stdout"].replace("45 0 10.21", "45 10 10.21")
    metric = tmp_path / "out/TiltSeries_Metrics.csv"
    metric.write_text(metric.read_text().replace("21020,0,", "21020,10,"))
    partner = tmp_path / "out/sample_CTF_Imod.txt"
    header, *rows = partner.read_text().splitlines()
    phase = "\n".join([header.replace("1 ", "5 ", 1), *[r + " 10.00" for r in rows]])
    partner.write_text(phase)
    assert read(**cfg).model.fit[1].phase_rad == 0.1745
    partner.write_text(phase.replace("-10.0 -10.0", "18510.00 18510.00"))
    with pytest.raises(ValueError, match="IMOD CTF tilt"):
        read(**cfg)
