"""Portable signed and negative cases for the e7823d2 / 1.1.2 handoff."""

import hashlib
import json
import math

import mrcfile
import numpy as np
import pytest

from wedgetomo import entry, intake_pixels, intake_records, relion_star, science
from wedgetomo import relion_align as api
from wedgetomo import relion_align_at2 as at

PARAMS = {"thickness_nm": 25.6}
WBP = dict(**PARAMS, wbp_depth_px=128, wbp_bin=2)
SUMMARY = (
    "Written out: out/aligned_tilt_series.star\nDone! Written out: out/logfile.pdf"
)
ARGS = (
    "-InMrc out/external/S4/S4.mrc -OutMrc out/external/S4/S4_aligned.mrc "
    "-AngFile out/external/S4/S4.rawtlt -ImgDose 2 -AlignZ 64 -volZ 0 -TiltAxis 11 -TiltCor -1 -Gpu 0"
)
CONTROLS = """-AlignZ 64
-VolZ 0
-OutBin 1.00
-TiltAxis 11.00 1.00
-Gpu 0
-TiltCor -1.00 0.00
-PixSize 0.00
-ImgDose 2.00
-Kv 0.00
-Cs 0.00
-FlipVol 0
-FlipInt 0
-Wbp 0
-Patch 0 0
-Align 1
-OutImod 0
-DarkTol 0.70
-IntpCor 1

Remove dark images: done.
Skip CTF estimation
Pixel size: 4.000000
Best tilt axis: 48, Score: 0.91
New tilt axis: 11.32
Best tilt axis: 49, Score: 0.82
New tilt axis: 11.22
Rot center Z: 0 0.25 0.25
# Projection matching measurements
# tilt angle   x shift   y shift
"""


def plane(k):
    pixels = np.full((512, 512), k + 1, dtype="<f4")
    pixels[10, k] = 0
    return pixels


def member(*, n=31, pitch=4, skip=None, gap=False, axis=11, perturb=0):
    views = []
    images = []
    for i in range(n):
        # Sections follow nonmonotone acquisition, and indices served to AT2
        # follow signed nominal angle. No assumption that section equals rank.
        k = (i + 7) % n
        theta = (1 if k % 2 == 0 else -1) * 4 * ((k + 1) // 2)
        views.append(
            dict(
                id=f"r{i}",
                section=i,
                acquisition=k + 1,
                tilt_deg=theta + (perturb if i == 1 else 0),
                prior_e_A2=2 * k + int(gap),
                exposure_e_A2=2,
                exclusion="retake" if i == skip else None,
            )
        )
        images.append(
            dict(
                view=f"r{i}",
                file=dict(
                    path=f"src/v{i}.mrc", sha256=hashlib.sha256(bytes([i])).hexdigest()
                ),
                plane_sha256=hashlib.sha256(plane(i)).hexdigest(),
            )
        )
    source = dict(
        kind="views",
        encoding="mrc2014-f32",
        xy=[512, 512],
        pitch_A=pitch,
        axis_deg=axis,
        sampling_note="synthetic",
        state="motion-corrected-unweighted-no-ctf",
        preparation="unweighted",
        optics=dict(
            voltage_kV=300, amplitude_contrast=0.07, cs_mm=2.7, defocus_hand="positive"
        ),
        gain_applied=False,
        views=views,
        images=images,
    )
    req = entry.Request.model_validate_json(
        json.dumps(dict(format="wedge.intake/1", series="test", source=source))
    )
    meta = science.Resource(
        role="intake.json", path="intake.json", kind="metadata", sha256="0" * 64
    )
    return intake_records.regular(req, (meta, *intake_pixels.files(req).values()), None)


def write(root, job):
    folder = root / "out/external/S4"
    folder.mkdir(parents=True)
    (root / "out/out").mkdir()
    args = ARGS
    if job.wbp:
        args = args.replace("-volZ 0", "-FlipVol 1 -volZ 128 -OutBin 2 -Wbp 1")
    (root / "trace.json").write_text(
        json.dumps(
            [
                dict(program="AreTomo2", arguments=args.split(), exit=0),
                dict(program="gs", arguments=[], exit=0),
            ]
        )
    )
    (root / "out/logfile.pdf").write_bytes(b"report")
    (folder / "S4.com").write_text(
        "AreTomo2 " + args + " > out/external/S4/S4.log 2>&1"
    )
    angles = []
    log = CONTROLS
    lines = [
        "# AreTomo Alignment / Priims bprmMn",
        "# RawSize = 512 512 31",
        "# NumPatches = 0",
        "# SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT",
    ]
    rows = []
    active = job.ledger.active
    with mrcfile.new_mmap(folder / "S4.mrc", shape=(31, 512, 512), mrc_mode=2) as f:
        f.voxel_size = 4
        for i, v in enumerate(active):
            f.data[i] = plane(v.section)
            angles.append(f"{v.nominal_deg} {v.acquisition - 1}")
            if v.nominal_deg:
                log += f"{v.nominal_deg} -0.01 0.02\n"
            lines.append(f"{i} 11.2152 1 1.4 -0.5 1 1 1 0 {v.nominal_deg}")
            rows.append(
                dict(
                    **job.ledger.row(v),
                    TomoXTilt=0,
                    TomoYTilt=v.nominal_deg,
                    TomoZRot=11.2152,
                    TomoXShiftAngst=5.6,
                    TomoYShiftAngst=-2,
                )
            )
    if job.wbp:
        log = (
            log.replace("-VolZ 0", "-VolZ 128")
            .replace("-OutBin 1", "-OutBin 2")
            .replace("-Wbp 0", "-Wbp 1")
            .replace("-FlipVol 0", "-FlipVol 1")
        ) + "\nWBP Recon:\nflip volume completed.\n"
        (root / "out/tomograms").mkdir()
        # A ramp in Z distinguishes the pre-flip XZ projection from the map.
        # An off-center peak is visible in both projections.
        with mrcfile.new_mmap(root / at.VOLUME, shape=(64, 256, 256), mrc_mode=2) as f:
            f.voxel_size = 8
            f.data[:] = np.arange(64, dtype=np.float32)[:, None, None]
            f.data[2, 13, 5] += 7
        xy = np.full((256, 256), sum(range(64)), dtype=np.float32)
        xy[13, 5] += 7
        xz = np.empty((64, 256), dtype=np.float32)
        xz[:] = np.arange(63, -1, -1)[:, None] * 256
        xz[61, 5] += 7
        for name, field in (("XY", xy), ("XZ", xz)):
            with mrcfile.new(folder / f"S4_aligned_proj{name}.mrc", data=field) as f:
                f.voxel_size = 1
    else:
        with mrcfile.new_mmap(root / at.ALIGNED, shape=(31, 512, 512), mrc_mode=2) as f:
            f.voxel_size = 4
            for i in range(31):
                f.data[i] = plane(i)
    (folder / "S4.rawtlt").write_text("\n".join(angles) + "\n")
    (folder / "S4.aln").write_text("\n".join(lines) + "\n")
    (folder / "S4.log").write_text(
        log
        + "\nStart Fourier cropping ......\nSaving "
        + at.ALIGNED
        + "\nProcess thread exits.\n"
    )
    h = dict(**job.ledger.header(at.TABLE), TomoZRot=11.2152, AreTomoTiltAxisScore=0.91)
    if job.wbp:
        h.update(
            TomoReconstructedTomogram="out/tomograms/rec_S4.mrc",
            TomoTomogramBinning=2,
            TomoSizeX=512,
            TomoSizeY=512,
            TomoSizeZ=128,
        )
    (root / (at.TOMOGRAMS if job.wbp else api.OUT)).write_bytes(
        relion_star.encode("global", [h])
    )
    (root / at.TABLE).write_bytes(relion_star.encode("S4", rows))


def test_signed_projection_consume_reload(tmp_path):
    m = member()
    job = api.plan(tmp_path, m, api.AT2, PARAMS)
    assert isinstance(job, at.Plan)
    assert job.command.arguments == (
        "--aretomo2",
        "--gpu",
        "0",
        "--i",
        "alignment.star",
        "--o",
        "out/",
        "--tomogram_thickness",
        "25.6",
    )
    assert len(job.sources) == 31 and set(job.controls) == {
        "alignment.star",
        "original_views.star",
    }
    raw = relion_star.parse(job.controls["original_views.star"])["S4"]
    assert [float(r["MicrographPreExposure"]) for r in raw] == list(range(0, 62, 2))
    write(tmp_path, job)
    result = job.read(tmp_path, SUMMARY)
    loaded = at.Result.model_validate_json(result.model_dump_json())
    assert loaded == result
    a = loaded.model
    assert not a.dose_weighted and not a.ctf_applied
    assert a.aln[0].rank == 29 and a.aln[0].sec == 0 and a.views[0].section == 22
    assert a.quality.reported_max_score == 0.91 and a.quality.axis_scores[-1] == 0.82
    # Unbinned Å point, signed angle -60. A positive Z landmark moves left.
    for i in (0, 15, 30):
        t = math.radians(i * 4 - 60)
        q = math.radians(11.2152)
        x = 15 * math.cos(t) + 9 * math.sin(t)
        expected = (
            255.5 + x * math.cos(q) + 7 * math.sin(q) + 1.4,
            255.5 + x * math.sin(q) - 7 * math.cos(q) - 0.5,
        )
        pos = (60, -28, 36)
        assert np.allclose(a.detector_px(i, pos), expected, rtol=0, atol=1e-10)
        assert np.allclose(
            a.star_px(i, pos), np.array(expected) + 0.5, rtol=0, atol=1e-10
        )
    assert a.detector_px(0, (0, 0, 36))[0] < a.detector_px(0, (0, 0, -36))[0]
    retained, extra = api.space(m, api.AT2, PARAMS)
    assert (
        extra
        > retained
        > sum((tmp_path / item.path).stat().st_size for item in result.assets)
    )
    for name, first, second in [
        (at.BASE + ".aln", "NumPatches = 0", "NumPatches = 1"),
        (at.BASE + ".aln", "0 11.2152", "1 11.2152"),
        (at.BASE + ".aln", "1.4 -0.5", "-1.4 -0.5"),
        (at.BASE + ".rawtlt", "-60.0 29", "-60.0 30"),
        (at.BASE + ".rawtlt", "-60.0 29", "60.0 29"),
        (
            at.BASE + ".log",
            "Start Fourier cropping",
            "Dose weighting and Fourier cropping",
        ),
        (at.BASE + ".log", "-TiltCor -1", "-TiltCor 0"),
        (at.BASE + ".log", "0.91", "0.82"),
        (at.BASE + ".log", "Pixel size: 4", "Pixel size: 2"),
        (at.BASE + ".log", "Process thread exits.", ""),
        ("trace.json", '"exit": 0', '"exit": 1'),
        (at.BASE + ".com", "-Gpu 0", "-Gpu 1"),
    ]:
        p = tmp_path / name
        data = p.read_text()
        assert first in data
        p.write_text(data.replace(first, second, 1))
        with pytest.raises(ValueError):
            job.read(tmp_path, SUMMARY)
        p.write_text(data)
    with mrcfile.mmap(tmp_path / (at.BASE + ".mrc"), mode="r+") as f:
        f.data[0] = f.data[1]
    with pytest.raises(ValueError, match="identity"):
        job.read(tmp_path, SUMMARY)


@pytest.mark.parametrize(
    "kw,p",
    [
        ({}, {}),
        ({}, dict(thickness_nm=25.61)),
        ({}, dict(thickness_nm=25.6, patch_size_nm=24)),
        (dict(skip=3), PARAMS),
        (dict(gap=True), PARAMS),
        (dict(perturb=0.001), PARAMS),
        (dict(axis=0), PARAMS),
        (dict(n=19), PARAMS),
        (dict(pitch=5), dict(thickness_nm=32)),
    ],
)
def test_preflight_boundaries(tmp_path, kw, p):
    m = member(**kw)
    with pytest.raises(ValueError):
        api.plan(tmp_path, m, api.AT2, p)


def test_wbp_volume_orientation_and_reload(tmp_path):
    source = member()
    job = api.plan(tmp_path, source, api.AT2_WBP, WBP)
    assert isinstance(job, at.Plan) and job.wbp
    args = job.command.arguments
    assert "--aretomo_reconstruct" in args
    assert args[args.index("--aretomo_VolZ") + 1] == "128"
    assert args[args.index("--aretomo_OutBin") + 1] == "2"
    write(tmp_path, job)
    result = job.read(tmp_path, SUMMARY)
    assert isinstance(result, at.WbpResult)
    loaded = at.WbpResult.model_validate_json(result.model_dump_json())
    assert loaded == result
    assert loaded.operation == api.AT2_WBP
    density = loaded.volume
    assert density.shape_xyz == (256, 256, 64)
    assert density.pitch_A == 8 and loaded.model.pitch_in_stack_A == 4
    assert density.header_origin_A == (0, 0, 0)
    assert density.centered_origin_A == (-1020, -1020, -252)
    assert density.mean == 31.5 + 7 / (64 * 256 * 256)
    assert [side.plane for side in density.diagnostics] == ["XY", "XZ"]
    for side in density.diagnostics:
        assert side.header_pitch_A == (1, 1, 1)
        assert side.agrees_with_volume_sum and not side.use_as_calibration
    assert at.VOLUME in {a.path for a in result.assets}
    assert at.ALIGNED not in {a.path for a in result.assets}
    retained, extra = api.space(source, api.AT2_WBP, WBP)
    assert (
        extra
        > retained
        > sum((tmp_path / a.path).stat().st_size for a in result.assets)
    )
    sidecar = tmp_path / "out/external/S4/S4_aligned_projXZ.mrc"
    with mrcfile.mmap(sidecar, mode="r+") as f:
        f.data[:] = f.data[::-1].copy()
    revised = job.read(tmp_path, SUMMARY)
    assert not revised.volume.diagnostics[-1].agrees_with_volume_sum
    assert revised.volume.pixel_sha256 == density.pixel_sha256
    for name, expected, wrong in (
        (at.BASE + ".log", "-Wbp 1", "-Wbp 0"),
        (at.BASE + ".log", "flip volume completed.", ""),
        (at.BASE + ".com", "-FlipVol 1", "-FlipVol 0"),
        (at.TOMOGRAMS, "128", "64"),
        (at.TOMOGRAMS, "rec_S4.mrc", "other.mrc"),
    ):
        path = tmp_path / name
        saved = path.read_text()
        assert expected in saved
        path.write_text(saved.replace(expected, wrong, 1))
        with pytest.raises(ValueError):
            job.read(tmp_path, SUMMARY)
        path.write_text(saved)
    with mrcfile.mmap(tmp_path / at.VOLUME, mode="r+") as f:
        f.voxel_size = 4
    with pytest.raises(ValueError, match="sampling"):
        job.read(tmp_path, SUMMARY)


@pytest.mark.parametrize(
    "key,kw,params",
    [
        (api.AT2, {}, WBP),
        (api.AT2_WBP, {}, PARAMS),
        (api.AT2_WBP, {}, dict(WBP, wbp_bin=1)),
        (api.AT2_WBP, {}, dict(WBP, wbp_depth_px=64)),
        (api.AT2_WBP, dict(n=25), WBP),
        (api.AT2_WBP, dict(pitch=2), dict(WBP, thickness_nm=12.8)),
    ],
)
def test_wbp_preserves_the_measured_domain(tmp_path, key, kw, params):
    with pytest.raises(ValueError):
        api.plan(tmp_path, member(**kw), key, params)


@pytest.mark.parametrize(
    ("n", "pitch", "thickness"), [(21, 2, 12.8), (25, 3, 19.2), (31, 4, 25.6)]
)
def test_unbinned_depth_and_endpoints(tmp_path, n, pitch, thickness):
    source = member(n=n, pitch=pitch)
    job = api.plan(tmp_path, source, api.AT2, dict(thickness_nm=thickness))
    assert isinstance(job, at.Plan)
    assert len(job.sources) == n
    assert job.ledger.active[0].nominal_deg == -2 * (n - 1)
    assert job.ledger.active[-1].nominal_deg == 2 * (n - 1)
    args = job.command.arguments
    assert float(args[args.index("--tomogram_thickness") + 1]) == thickness
    assert math.isclose(job.thickness_nm * 10 / pitch, 64)
    with pytest.raises(ValueError):
        api.plan(tmp_path, source, api.AT2, dict(thickness_nm=thickness * 2))
