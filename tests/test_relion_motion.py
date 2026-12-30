"""Frame, detector and motion conventions. No native executable is required."""

from itertools import product

import numpy as np
import pytest
from entry_fixtures import PITCH
from test_relion_movie import member

from wedgetomo import processing, relion_star, science
from wedgetomo import relion_motion as motion


@pytest.mark.parametrize("transpose,x,y", tuple(product([False, True], repeat=3)))
def test_gain_matches_rotated_then_reflected_rectangular_grid(transpose, x, y):
    gain = science.Gain(
        asset="gain.mrc", operation="multiply", transpose=transpose, flip_x=x, flip_y=y
    )
    angle, flip = motion.orientation(gain)
    raw = np.arange(15).reshape(5, 3)
    oriented = raw.T if transpose else raw
    expected = oriented[:: (-1 if y else 1), :: (-1 if x else 1)]
    rotated = np.rot90(raw, -angle)
    assert np.array_equal(
        rotated[:: (-1 if flip == 1 else 1), :: (-1 if flip == 2 else 1)], expected
    )
    with pytest.raises(ValueError, match="multiplicative"):
        motion.orientation(gain.model_copy(update={"operation": "divide"}))


@pytest.mark.parametrize(
    "params",
    [
        {"patch_x": 3},
        {"patch_x": 2, "patch_y": 2},
        {"group_frames": 2},
        {"first_frame_sum": 4, "last_frame_sum": 2},
        {"bin_factor": 1.5},
        {"no_early_binning": True, "bin_factor": 2},
        {
            "dose_weighting": True,
            "bin_factor": 2,
            "no_early_binning": True,
            "save_noDW": True,
        },
        {"even_odd_split": True, "dose_weighting": True},
        {"save_noDW": True},
        {"ps_size": 128},
        {"ps_size": 255, "grouping_for_ps": 2},
        {"dose_per_frame": 0.25},
        {"gain_rot": 1},
        {"eer_grouping": 2},
        {"only_do_unfinished": True},
        {"use_motioncor2": True},
        {"dose_motionstats_cutoff": -1},
        {"ccf_downsample": 1.1},
        {"bfactor": 0.0},
        {"skip_defect": 1},
    ],
)
def test_unsupported_scientific_combinations(params):
    with pytest.raises(ValueError):
        motion.Options.model_validate(params)


def test_movie_plan_preserves_original_exposure_and_acquisition(tmp_path):
    source = member(tmp_path, "movies")
    settings = dict(
        dose_weighting=True,
        save_noDW=True,
        even_odd_split=True,
        preexposure=0.5,
        first_frame_sum=2,
        grouping_for_ps=3,
        ps_size=128,
    )
    p = motion.plan(tmp_path, source, motion.KEY, settings)
    assert p.command.program == "relion_run_motioncorr"
    args = p.command.arguments
    assert "--use_own" in args and "--use_motioncor2" not in args
    for flag, value in (
        ("j", 1),
        ("gain_rot", 1),
        ("gain_flip", 0),
        ("dose_per_frame", 0.25),
        ("preexposure", 0.5),
    ):
        assert float(args[args.index("--" + flag) + 1]) == value
    rows = relion_star.parse(p.controls["views.star"])["WT"]
    assert [float(r["MicrographPreExposure"]) for r in rows] == [0.0, 4.0, 6.0]
    assert all(r["TomoTiltMovieFrameCount"] == "8" for r in rows)
    assert p.gain_path == "motion/gain.mrc"
    assert set(p.sources) == {
        "movies/v0000.mrc",
        "movies/v0001.mrc",
        "movies/v0003.mrc",
        "gain.mrc",
    }
    assert set(p.inputs) == {"intake.json", *(a.role for a in p.sources.values())}
    output = motion.plan(
        tmp_path,
        source,
        motion.KEY,
        dict(bin_factor=2, dose_weighting=True, no_early_binning=True),
    )
    assert output.output_xy == (128, 96) and output.pitch_A == 2 * PITCH
    assert output.options.prescale == 1 and not output.options.unweighted
    normalized = p.options.model_dump(mode="json")
    assert motion.Options.model_validate(normalized) == p.options
    assert {v.name for v in processing._values(normalized)} == set(normalized)
    retained, scratch = motion.space(source, motion.KEY, settings)
    assert scratch >= retained + sum(r.size for r in p.sources.values())
    for bad in (
        dict(first_frame_sum=7),
        dict(last_frame_sum=9),
        dict(grouping_for_ps=10),
        dict(grouping_for_ps=2, ps_size=256),
        dict(patch_x=3, patch_y=4),
    ):
        with pytest.raises(ValueError):
            motion.plan(tmp_path, source, motion.KEY, bad)


def test_unequal_frame_dose_is_not_averaged(tmp_path):
    src = member(tmp_path, "movies", nonuniform=True)
    with pytest.raises(ValueError, match="unequal"):
        motion.plan(tmp_path, src, motion.KEY, dict(dose_weighting=True))


def test_voltage_gates_weighting(tmp_path):
    src = member(tmp_path, "movies", voltage=120)
    assert motion.plan(tmp_path, src, motion.KEY, {}).calibration.voltage_kV == 120
    with pytest.raises(ValueError, match="kV"):
        motion.space(src, motion.KEY, dict(dose_weighting=True))


def local_data():
    p = motion.Options(
        first_frame_sum=2, patch_x=3, patch_y=3, group_frames=2, bin_factor=2
    )
    shifts = [
        (-9999, -9999),
        (0, 0),
        (-3, 4),
        (-3, 4),
        (-3, 4),
        (-3, 4),
        (0, 0),
        (0, 0),
    ]
    coefficients = np.zeros(36)
    coefficients[3] = 2
    coefficients[18 + 10] = -1
    rows = {
        "global_shift": [
            dict(
                MicrographFrameNumber=str(i),
                MicrographShiftX=str(x),
                MicrographShiftY=str(y),
            )
            for i, (x, y) in enumerate(shifts, 1)
        ],
        "local_motion_model": [
            dict(MotionModelCoeffsIdx=str(i), MotionModelCoeff=str(v))
            for i, v in enumerate(coefficients)
        ],
        "local_shift": [
            dict(
                MicrographFrameNumber=str(frame),
                CoordinateX=str(x),
                CoordinateY=str(y),
                MicrographShiftX=".2",
                MicrographShiftY="-.3",
            )
            for x, y, frame in product((80, 160, 240), (44, 88, 132), (3, 5, 7))
        ],
    }
    log = """Frames to be used: 2 3 4 5 6 7 8
 | 2 3 | 4 5 | 6 7 8 |
Detected 0 hot pixels to be corrected.
Fixed hot pixels.
Iteration 1: RMSD = 0.05 px
Local alignments:
Iteration 1: RMSD = 0.02 px
Polynomial fit RMSD: X = 0.015 px Y = 0.021 px
"""
    return p, rows, log


def test_nonuniform_groups_and_local_correction():
    p, rows, log = local_data()
    assert p.groups(8) == ((2, 3), (4, 5), (6, 7, 8))
    groups = motion.Options(patch_x=3, patch_y=3, group_frames=4).groups(15)
    assert [len(g) for g in groups] == [4, 5, 6]
    model = motion._trajectory(rows, log, p.groups(8), (512, 384), 8, p)
    assert [patch.centre_frame for patch in model.patches[:3]] == [3.0, 5.0, 7.5]
    assert model.global_iteration_rmsd_px == (0.05,) and model.fit_rmsd_px == (
        0.015,
        0.021,
    )
    assert model.global_xy_px[0] is None
    assert model.correction_px(2, 120, 36) == (0, 0)
    # u=-1/4, v=1/4, time=2. Add twice the fitted (2ut, -vt²) to (-3,4).
    assert model.correction_px(4, 128, 288) == (-5, 2)
    assert model.correction_px(4, 384, 96) == (-1, 6)
    assert model.correction_px(4, 256, 192) == (-3, 4)
    for args in ((1, 22, 33), (0, 22, 33), (4, 0, -1), (4, 512, 44), (9, 0, 0)):
        with pytest.raises(ValueError):
            model.correction_px(*args)
    doses = tuple(0.5 + i * 0.5 for i in range(1, 9))
    pixels = motion._distances(model, doses, 2, 1)
    angstrom = motion._distances(model, doses, 2, 2)
    assert (pixels.total, pixels.early, pixels.late) == (10, 5, 5)
    assert (angstrom.total, angstrom.early, angstrom.late) == (20, 10, 10)


@pytest.mark.parametrize(
    "defect",
    ["fallback", "frame", "missing", "group", "hot", "duplicate", "patch", "order"],
)
def test_missing_or_misassigned_observations(defect):
    p, rows, log = local_data()
    if defect == "fallback":
        del rows["local_motion_model"]
    if defect == "frame":
        rows["global_shift"][0]["MicrographShiftX"] = "0"
    if defect == "missing":
        rows["global_shift"][4]["MicrographShiftY"] = "-9999"
    if defect == "group":
        log = log.replace("4 5 | 6", "4 5 6 |")
    if defect == "hot":
        rows["hot_pixels"] = [dict(CoordinateX="1", CoordinateY="2")]
    if defect == "duplicate":
        rows["local_shift"][0] = rows["local_shift"][1]
    if defect == "patch":
        rows["local_shift"].pop()
    if defect == "order":
        rows["global_shift"].reverse()
    with pytest.raises(ValueError):
        motion._trajectory(rows, log, p.groups(8), (512, 384), 8, p)
