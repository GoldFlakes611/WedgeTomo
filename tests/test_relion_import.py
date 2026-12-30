"""Synthetic ZValue and chronological STAR associations, independent of local RELION."""

import hashlib
import json

import pytest

from wedgetomo import entry, intake_pixels, intake_records, relion_star, science
from wedgetomo import relion_import as api

ORDER = (3, 1, 2)
MTF = b"data_\n\nloop_\n_rlnResolutionInversePixel #1\n_rlnMtfValue #2\n0 1\n0.25 0.8\n0.5 0.1\n"
PARAMS = {
    "prefix": "WT",
    "invert_defocus_handedness": False,
    "dose_per_movie_frame": 0.25,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def member(root, *, corrected=False, hand="unknown", change=None, mtf=None):
    views, images, movies = [], [], []
    md = [
        "ImageSize = 16 16",
        "Voltage = 300",
        "PixelSpacing = 4",
        "ImageFile = demo.mrc",
    ]
    for section, i in enumerate(ORDER):
        label = f"WT_demo_{i}.mrc"
        tilt = {1: 0, 2: -6, 3: 6}[i]
        views.append(
            dict(
                id=f"v{i}",
                section=section,
                acquisition=i,
                tilt_deg=tilt,
                exposure_e_A2=2,
                prior_e_A2=2 * (i - 1),
                exclusion="blocked" if i == 2 else None,
            )
        )
        file = dict(path="original/" + label, sha256=sha(label.encode()))
        movies.append(dict(view=f"v{i}", file=file, frames=8, uniform_e_A2=0.25))
        images.append(dict(view=f"v{i}", file=file, plane_sha256=sha(bytes([i]))))
        md.extend(
            [
                f"[ZValue = {section}]",
                f"StagePosition = 0 {i}",
                f"TiltAngle = {tilt}",
                f"DateTime = 14-Feb-25 09:12:0{i}",
                "NumSubFrames = 8",
                f"SubFramePath = D:\\movie\\{label}",
                "ExposureDose = 2",
                f"PriorRecordDose = {2 * (i - 1)}",
                "TargetDefocus = -2.05",
                "RotationAngle = 13",
            ]
        )
    raw = "\n".join(md) + "\n"
    if change:
        raw = raw.replace(*change, 1)
    metadata = root / "demo.mdoc"
    metadata.write_text(raw)
    source = dict(
        encoding="mrc2014-f32",
        xy=[16, 16],
        pitch_A=4,
        axis_deg=13,
        sampling_note="independent",
        optics=dict(
            voltage_kV=300,
            amplitude_contrast=0.07,
            cs_mm=2.7,
            defocus_hand=hand,
            specimen_hand="negative",
        ),
        views=views,
    )
    if corrected:
        source.update(
            kind="views",
            state="motion-corrected-unweighted-no-ctf",
            preparation="unweighted",
            gain_applied=False,
            images=images,
        )
    else:
        source.update(kind="movies", movies=movies, gain=None)
    request = {
        "format": "wedge.intake/2",
        "series": "synthetic",
        "source": source,
        "native": {
            "profile": "relion-serialem-5.1.1-e7823d2",
            "views": [f"v{i}" for i in ORDER],
            "files": [dict(path=metadata.name, sha256=sha(raw.encode()))],
        },
    }
    if mtf is not None:
        (root / "detector.star").write_bytes(mtf)
        request["native"]["files"].append(dict(path="detector.star", sha256=sha(mtf)))
    doc = entry.Request.model_validate_json(json.dumps(request))
    asset = science.Resource(
        role="intake.json",
        kind="metadata",
        path="intake.json",
        sha256=sha(json.dumps(request).encode()),
    )
    return intake_records.regular(
        doc, (asset, *intake_pixels.files(doc).values()), None
    )


def output(root, *, corrected=False, wrong=None, mtf=None):
    out = root / "out"
    (out / "tilt_series").mkdir(parents=True)
    name = "WT_demo"
    header = dict(
        TomoName=name,
        TomoTiltSeriesStarFile="out/tilt_series/WT_demo.star",
        Voltage=300,
        SphericalAberration=2.7,
        AmplitudeContrast=0.07,
        MicrographOriginalPixelSize=4,
        TomoHand=-1 if corrected else 1,
        OpticsGroupName="WC",
    )
    if corrected:
        header["TomoTiltSeriesPixelSize"] = 4
    if mtf is not None:
        header["MtfFileName"] = mtf
    rows = []
    for i, t in enumerate([0, -6, 6], 1):
        r = dict(
            TomoNominalStageTiltAngle=t,
            TomoNominalTiltAxisAngle=13,
            MicrographPreExposure=2 * (i - 1),
            TomoNominalDefocus=-2.05,
        )
        if corrected:
            r["MicrographName"] = f"full/WT_demo_{i}.mrc"
        else:
            r.update(
                MicrographMovieName=f"movies/WT_demo_{i}.mrc", TomoTiltMovieFrameCount=8
            )
        rows.append(r)
    if wrong == "missing":
        rows.pop(1)
    elif wrong == "swapped":
        rows.reverse()
    elif wrong:
        key, val = wrong
        (header if key in header else rows[1])[key] = val
    (out / "tilt_series.star").write_bytes(relion_star.encode("global", [header]))
    (out / "tilt_series/WT_demo.star").write_bytes(relion_star.encode(name, rows))


@pytest.mark.parametrize("corrected", [False, True])
def test_true_order_hand_units_and_reloaded_rows(tmp_path, corrected):
    m = member(tmp_path, corrected=corrected)
    api.validate(m, (tmp_path / "demo.mdoc").read_bytes())
    options = (
        dict(
            prefix="WT",
            images_are_motion_corrected=True,
            dose_per_tilt_image=2,
            invert_defocus_handedness=True,
        )
        if corrected
        else PARAMS
    )
    p = api.plan(tmp_path, m, api.KEY, options)
    assert p.inputs.keys() == {r.role for r in p.sources.values()}
    assert p.command.program == "relion_python_tomo_import"
    assert p.command.arguments[0] == "SerialEM"
    assert ("--images-are-motion-corrected" in p.command.arguments) == corrected
    assert ("--dose-per-movie-frame" in p.command.arguments) != corrected
    assert ("full/*.mrc" if corrected else "movies/*.mrc") in p.command.arguments
    assert api.ROLE in p.inputs and "demo.mdoc" in p.sources
    retained, scratch = api.space(m, api.KEY, options)
    assert scratch > retained > 0
    output(tmp_path, corrected=corrected)
    result = p.read(tmp_path, "")
    got = api.Result.model_validate_json(result.model_dump_json())
    assert got == result
    assert got.view_ids == ("v1", "v2", "v3")
    assert [v.section for v in got.ledger.views] == [1, 2, 0]
    assert [v.prior_e_A2 for v in got.ledger.views] == [0, 2, 4]
    assert got.ledger.views[1].exclusion == "blocked"
    assert got.ledger.specimen_hand == "negative"
    assert got.defocus_hand == (-1 if corrected else 1)
    assert all(a.sha256 == sha((tmp_path / a.path).read_bytes()) for a in got.assets)


@pytest.mark.parametrize(
    "change",
    [
        ("StagePosition = 0 3", ""),
        ("09:12:03", "09:12:01"),
        ("09:12:01", "09:12:04"),
        ("WT_demo_3.mrc", "WT_demo_2.mrc"),
        ("PriorRecordDose = 4", "PriorRecordDose = 2"),
        ("RotationAngle = 13", "RotationAngle = -13"),
        ("TiltAngle = 6", "TiltAngle = -6"),
        ("NumSubFrames = 8", "NumSubFrames = 7"),
        ("ImageSize = 16", "ImageSize = 15"),
    ],
)
def test_detect_mdoc_disagreement_at_intake(tmp_path, change):
    m = member(tmp_path, change=change)
    with pytest.raises(ValueError):
        api.validate(m, (tmp_path / "demo.mdoc").read_bytes())


@pytest.mark.parametrize(
    "wrong",
    [
        "missing",
        "swapped",
        ("MicrographPreExposure", 4),
        ("MicrographMovieName", "movies/WT_demo_3.mrc"),
        ("TomoHand", -1),
        ("OpticsGroupName", "other"),
        ("TomoTiltMovieFrameCount", 9),
        ("TomoNominalStageTiltAngle", 6),
        ("TomoNominalDefocus", 2.05),
        ("MicrographOriginalPixelSize", 2),
    ],
)
def test_unusable_native_outputs(tmp_path, wrong):
    p = api.plan(tmp_path, member(tmp_path), api.KEY, PARAMS)
    output(tmp_path, wrong=wrong)
    with pytest.raises(ValueError):
        p.read(tmp_path, "")


def test_explicit_calibration_and_boundaries(tmp_path):
    m = member(tmp_path)
    for overrides in (
        {},
        dict(PARAMS, prefix="wrong"),
        dict(PARAMS, images_are_motion_corrected=True),
        dict(PARAMS, dose_per_tilt_image=2),
        dict(PARAMS, dose_per_movie_frame=0.26),
    ):
        with pytest.raises(ValueError):
            api.plan(tmp_path, m, api.KEY, overrides)
    calibrated = member(tmp_path, hand="positive")
    p = api.plan(tmp_path, calibrated, api.KEY, {})
    assert p.dose_option == "dose-per-tilt-image" and p.dose == 2
    assert "--no-invert-defocus-handedness" in p.command.arguments
    with pytest.raises(ValueError, match="hand"):
        api.plan(
            tmp_path, calibrated, api.KEY, dict(PARAMS, invert_defocus_handedness=True)
        )


@pytest.mark.parametrize("corrected", [False, True])
def test_mtf_reference_in_original_sampling(tmp_path, corrected):
    m = member(tmp_path, corrected=corrected, mtf=MTF)
    raw = (tmp_path / "demo.mdoc").read_bytes()
    api.validate(m, raw, MTF)
    p = api.plan(
        tmp_path,
        m,
        api.KEY,
        dict(
            prefix="WT",
            images_are_motion_corrected=corrected,
            invert_defocus_handedness=corrected,
            dose_per_tilt_image=2.0,
            use_mtf=True,
        ),
    )
    assert p.sources["mtf.star"].role == api.MTF_ROLE
    assert p.inputs[api.MTF_ROLE] == sha(MTF)
    cli = p.command.arguments
    assert cli[cli.index("--mtf-file") + 1] == "mtf.star"
    output(tmp_path, corrected=corrected, mtf="mtf.star")
    result = p.read(tmp_path, "")
    curve = api.Result.model_validate_json(result.model_dump_json()).ledger.mtf
    assert curve.file.path == "mtf.star" and curve.file.sha256 == sha(MTF)
    assert not curve.applied and curve.frequencies_inv_A == (0, 0.0625, 0.125)
    assert [q.value for q in curve.points] == [1, 0.8, 0.1]


@pytest.mark.parametrize(
    "bad",
    [
        MTF.replace(b"ResolutionInversePixel", b"Resolution"),
        MTF.replace(b"0.25", b"0.3"),
        MTF.replace(b"0.25", b"0.5"),
        MTF.replace(b"0.5 0.1", b"0.4 0.1"),
        MTF.replace(b"0.8", b"-0.8"),
        MTF.replace(b"0.8", b"nan"),
        MTF.split(b"0.25")[0],
    ],
)
def test_mtf_units_order_and_physical_bounds(tmp_path, bad):
    m = member(tmp_path, mtf=bad)
    with pytest.raises(ValueError):
        api.validate(m, (tmp_path / "demo.mdoc").read_bytes(), bad)


@pytest.mark.parametrize("ref", [None, "another.star"])
def test_mtf_asset_declaration_and_native_link_must_agree(tmp_path, ref):
    with pytest.raises(ValueError, match="use_mtf"):
        api.plan(tmp_path, member(tmp_path), api.KEY, dict(PARAMS, use_mtf=True))
    m = member(tmp_path, mtf=MTF)
    with pytest.raises(ValueError, match="use_mtf"):
        api.plan(tmp_path, m, api.KEY, PARAMS)
    for data in (None, MTF + b"\n"):
        with pytest.raises(ValueError, match="MTF"):
            api.validate(m, (tmp_path / "demo.mdoc").read_bytes(), data)
    p = api.plan(tmp_path, m, api.KEY, dict(PARAMS, use_mtf=True))
    output(tmp_path, mtf=ref)
    with pytest.raises(ValueError):
        p.read(tmp_path, "")
