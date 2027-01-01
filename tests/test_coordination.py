"""Pure request and physical checks for the installed demonstration. No jobs."""

import math
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from wedgetomo import aretomo_fit as at
from wedgetomo import fit_plan, profiles, requests, warp_plan
from wedgetomo.measured import Transform

DEMO = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/stage6/coordination.py")
)


def test_fork_replays_common_pin_and_preprocessing():
    parents = {"input": "a" * 32, "motion": "b" * 32, "stack": "c" * 32}
    steps = {}
    for label, key, prior, values in DEMO["STEPS"]:
        spec = DEMO["request"](key, parents[prior], values)
        assert requests.Request.model_validate_json(spec.model_dump_json()) == spec
        assert spec.build == profiles.get(key).build
        steps[label] = spec
    assert (
        steps["patch"].inputs
        == steps["fit"].inputs
        == [requests.Target(series="asym", pins={"series": parents["stack"]})]
    )
    assert steps["motion"].inputs[0].pins == {"movies": parents["input"]}
    assert steps["stack"].inputs[0].pins == {"views": parents["motion"]}
    assert steps["motion"].parameters == {"gain": "declared", "dose_weight": False}
    assert steps["patch"].parameters["tilt_axis_deg"] == 11
    assert steps["fit"].parameters == {"patches": [0, 0], "correct_ctf": False}
    assert steps["fit"].timeout_s == 1800


def trace(key, commands):
    return SimpleNamespace(
        producer=profiles.get(key).producer,
        operation=key,
        commands=commands,
        wrappers=(),
    )


def test_direct_programs_and_calibration():
    check = DEMO["programs"]
    motion = warp_plan.Run("motion", (512, 512), 4.0, ())
    check(trace("warp.motion", motion.portable()))
    check(trace("wedge.stack", ()))
    commands = fit_plan.recipe(SimpleNamespace(axis=11.0, low_dose=False), "imod.patch")
    patch = trace("imod.patch", [SimpleNamespace(program=s.argv[0]) for s in commands])
    check(patch)
    patch.wrappers = ("WarpTools ts_etomo_patches",)
    with pytest.raises(ValueError, match="delegated"):
        check(patch)
    args = "-Cmd 1 -kV 300 -CorrCTF 0 -TiltAxis 11 -1 -AtPatch 0 0"

    def aretomo(s):
        return trace(
            "aretomo3.fit", [SimpleNamespace(program="AreTomo3", arguments=s.split())]
        )

    check(aretomo(args))
    for before, after in [
        ("-Cmd 1", "-Cmd 0"),
        ("-kV 300", "-kV 0"),
        ("-kV 300", ""),
        ("-CorrCTF 0", "-CorrCTF 1"),
        ("11 -1", "-11 -1"),
        ("-AtPatch 0 0", "-AtPatch 2 2"),
    ]:
        with pytest.raises(ValueError):
            check(aretomo(args.replace(before, after)))


def test_task_must_succeed_and_use_the_pinned_series():
    req = DEMO["request"]("imod.patch", "a" * 32, {"tilt_axis_deg": 11})
    recipe = SimpleNamespace(receipt="f" * 64, request=req)
    task = SimpleNamespace(
        series="asym",
        pins=req.inputs[0].pins,
        state="succeeded",
        checks=dict.fromkeys(requests.POSTCHECKS, "passed"),
        attempt="d" * 32,
        revision="b" * 32,
    )
    batch = SimpleNamespace(
        state="succeeded",
        publication="c" * 32,
        omitted=[],
        profile=req.profile,
        preview=recipe.receipt,
        tasks=[task],
        batch="3" * 32,
        summary="result",
    )
    assert DEMO["published"](batch, recipe) is task
    for change in (
        {"pins": {"series": "c" * 32}},
        {"state": "interrupted"},
        {"checks": {}},
    ):
        batch.tasks = [SimpleNamespace(**(vars(task) | change))]
        with pytest.raises(ValueError, match="unverified"):
            DEMO["published"](batch, recipe)
    batch.state = "failed"
    with pytest.raises(ValueError, match="did not publish"):
        DEMO["published"](batch, recipe)


def test_diagnostic_files_cannot_be_overwritten(tmp_path):
    dest = tmp_path / "completed.json"
    DEMO["save"](dest, {"value": 1})
    with pytest.raises(FileExistsError):
        DEMO["save"](dest, {"value": 2})
    assert DEMO["load"](dest) == {"value": 1}


def test_two_coordinate_conventions_against_independent_asymmetric_points():
    a = math.radians(11)
    c, s = math.cos(a), math.sin(a)

    def detector(u, v):
        return (u * c - v * s, u * s + v * c)

    xyz = [(-33, 7, 49), (17, 39, -11), (54, -34, 62), (-12, -64, -51)]
    truth = dict(beads_xyz_px=xyz, views=[], pitch_A=4.0)
    angles = range(-60, 61, 4)
    sections = []
    native = []
    views = []
    # A genuine signed origin displacement projected by P plus a zero-mean
    # detector Y shift. The two projectors must predict the same raw position.
    for i, t in enumerate(angles):
        u = math.cos(math.radians(t))
        v = math.sin(math.radians(t))
        dy = (i - 15) / 10
        key = f"v{i:02}"
        truth["views"].append(
            dict(
                id=key,
                tilt_deg=t,
                raw_beads=[detector(u * x + v * z, y + dy) for x, y, z in xyz],
            )
        )
        rigid = Transform(matrix=(c, s, -s, c), shift_px=(0, -dy))
        views.append(SimpleNamespace(id=key, transform=SimpleNamespace(rigid=rigid)))
        sections.append(
            at.Section(
                id=key,
                source_section=i + (i >= 18),
                acquisition=i + 1,
                angle_deg=t,
                dose_e_A2=2,
            )
        )
        native.append(
            at.View(
                sec=i + 1,
                compact=i,
                rank=i + 1,
                angle_deg=t,
                axis_deg=11,
                shift_px=detector(-1.25 * u + 2.5 * v, dy - 0.75),
                patches=(),
            )
        )
    model = at.Model(
        inputs=at.Inputs(
            xy=(512, 512), pitch_A=4, axis_deg=11, sections=tuple(sections)
        ),
        rows=tuple(native),
        rank_base=1,
        dark=(),
        num_patches=0,
        alpha_deg=0,
        beta_deg=0,
        thickness_px=128,
        gauge_px=(1.25, 0.75, -2.5),
        aln_sha256="a" * 64,
        tlt_sha256="b" * 64,
        condition=math.sqrt(31 / sum(math.sin(math.radians(t)) ** 2 for t in angles)),
    )
    fit = DEMO["fit_projections"](model, truth)
    patch = DEMO["patch_projections"](SimpleNamespace(views=views[::-1]), truth)
    for measurements in (fit, patch):
        result = DEMO["probes"](truth, measurements)
        assert result["peak_px"] < 1e-10 and result["reversed_peak_px"] > 50
    for wrong in (patch[::-1], fit[:, :, ::-1], patch + [1.51, 0], fit / 4, patch[1:]):
        with pytest.raises(ValueError):
            DEMO["probes"](truth, wrong)
    miss = fit.copy()
    miss[3, 2, 0] += 3.01
    with pytest.raises(ValueError, match="held-out"):
        DEMO["probes"](truth, miss)


@pytest.mark.parametrize(
    "installation,device", [("missing", "unavailable"), ("available", "busy")]
)
def test_unavailable_worker_stops_at_discovery(monkeypatch, installation, device):
    def discovery(folder, label, *args):
        assert label == "motion-discovery" and args == (
            "science",
            "discover",
            "--profile",
            "warp.motion",
        )
        return {
            "profiles": [
                {"runtime": dict(installation=installation, files=[], device=device)}
            ]
        }

    monkeypatch.setitem(DEMO["run"].__globals__, "cli", discovery)
    with pytest.raises(ValueError, match="motion-discovery.json"):
        DEMO["run"](Path("unused"))


def test_projection_order_differs_from_chronology_and_keeps_retake_dose():
    angles = [0] + [s * i for i in range(4, 61, 4) for s in (-1, 1)]
    rows = []
    for angle in sorted(angles):
        i = angles.index(angle) + 1
        rows.append(dict(id=f"v{i:02}", acquisition=i + int(i >= 5), tilt_deg=angle))
    rejected = dict(id="retake", acquisition=5, tilt_deg=12)
    items = rows[:18] + [rejected] + rows[18:]
    views = []
    for j, row in enumerate(items):
        row["section"] = j
        views.append(
            SimpleNamespace(
                id=row["id"],
                section=j,
                acquisition=row["acquisition"],
                nominal_deg=row["tilt_deg"],
                effective_deg=row["tilt_deg"],
                exclusion="omitted" if row == rejected else None,
                prior_e_A2=2 * (row["acquisition"] - 1),
                dose_e_A2=2,
                frames=SimpleNamespace(count=6),
            )
        )
    truth = dict(views=rows, excluded=[rejected], axis_deg=11.0, pitch_A=4.0)
    member = SimpleNamespace(
        views=views,
        included=tuple(r["id"] for r in rows),
        axis_deg=11.0,
        frame=SimpleNamespace(xy=(512, 512), angpix=4.0),
        optics=SimpleNamespace(voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.07),
        gain=SimpleNamespace(
            operation="multiply", transpose=True, flip_x=True, flip_y=False
        ),
    )
    assert DEMO["ledger"](member, truth) == member.included
    views[19].prior_e_A2 -= 2
    with pytest.raises(ValueError, match="exposure mismatch"):
        DEMO["ledger"](member, truth)
    views[19].prior_e_A2 += 2
    member.gain.flip_x = False
    with pytest.raises(ValueError, match="calibration"):
        DEMO["ledger"](member, truth)
