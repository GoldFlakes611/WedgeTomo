"""Portable QC contracts, checked against actual model paths and physical units."""

import json
import math
import re

import pytest
from pydantic import ValidationError

from wedgetomo import (
    aretomo_fit,
    backend_quality,
    gpu_record,
    imod_beads,
    native_profiles,
    native_results,
    profiles,
    relion_ctf,
    relion_motion,
    science,
    warp_frames,
    warp_optics,
)
from wedgetomo.measured import Asset


def lookup(profile, key):
    result = backend_quality.discover(profile, field=key)
    assert result.count == 1
    assert len(result.families) == len(result.fields) == len(result.roots) == 1
    field = result.fields[0]
    assert field.id == key and field.family == result.families[0].id
    assert field.path and field.definition and field.unit and field.source
    return field


def test_registry_workers_and_all_profile_filters(monkeypatch):
    def no_probe(*args, **kwargs):
        pytest.fail("offline definitions requested a runtime probe")

    monkeypatch.setattr(profiles, "runtime", no_probe)
    report = backend_quality.discover()
    assert report.format == "wedge.qc-fields/1"
    assert report.count == len({f.id for f in report.fields})
    assert all(
        group.availability and group.population and group.limits
        for group in report.families
    )
    assert {
        p.profile for p in report.profiles if p.surface == "native"
    } == native_profiles.KEYS
    assert {p.profile for p in report.profiles if p.surface == "inherited"} == {
        "imod.patch",
        "aretomo3.global",
        "imod.tilt",
        "imod.tilt-gpu",
        "relion.cpu",
        "warp.motion",
        "warp.ctf",
        "warp.import",
        "warp.reconstruct",
    }
    assert {p.profile for p in report.profiles} == {
        name
        for name, spec in profiles.REGISTRY.items()
        if not name.startswith("wedge.") and spec.verdict == profiles.READY
    }
    all_ids = set()
    for owner in report.profiles:
        spec = profiles.get(owner.profile)
        assert (owner.engine, owner.build) == (spec.producer, spec.producer_build)
        assert owner.coupled == spec.coupled
        assert owner.guide.endswith(".md") and not owner.guide.startswith("/")
        result = backend_quality.discover(owner.profile)
        assert result.profiles == (owner,)
        assert all(group.profiles == (owner.profile,) for group in result.families)
        assert result.count > 0 and not result.unavailable
        all_ids.update(f.id for f in result.fields)
    assert all_ids == {f.id for f in report.fields}
    assert "MotionCor2" in backend_quality.help_text(report)


def _walk(schema, path, versions):
    """Resolve each field through the serialized arrays and relevant report variants."""

    def expand(node):
        if "$ref" in node:
            yield from expand(schema["$defs"][node["$ref"].split("/")[-1]])
        elif "anyOf" in node or "oneOf" in node:
            for branch in node.get("anyOf", node.get("oneOf")):
                yield from expand(branch)
        else:
            # Keep explicit null leaves, such as AreTomo3 CSV validity.
            # A null parent has no children and cannot resolve a nested path.
            yield node

    current = [schema]
    traversed = ""
    for part in re.findall(r"[\w]+|\[(?:\*|\d+)\]", path):
        matches = []
        for node in current:
            if part.startswith("["):
                if node.get("type") != "array":
                    continue
                if "prefixItems" in node:
                    items = node["prefixItems"]
                    if part != "[*]":
                        items = [items[int(part[1:-1])]]
                else:
                    items = [node["items"]]
            elif part in node.get("properties", {}):
                items = [node["properties"][part]]
            elif traversed == "report.timings_s":
                # Dynamic event names. These two are required in the native CSV.
                assert part in ("ProcessStart", "ProcessExit")
                items = [
                    value
                    for pattern, value in node.get("patternProperties", {}).items()
                    if re.fullmatch(pattern, part)
                ]
                if "additionalProperties" in node:
                    items.append(node["additionalProperties"])
            else:
                continue
            for candidate in items:
                matches.extend(expand(candidate))
        traversed += ("" if not traversed or part.startswith("[") else ".") + part
        if traversed in versions:
            matches = [
                m
                for m in matches
                if m.get("properties", {}).get("format", {}).get("const")
                == versions[traversed]
            ]
        assert matches, (path, traversed, versions)
        current = matches
    return current


def test_all_typed_paths_with_null_or_empty_arrays():
    data = backend_quality.discover()
    schemas = {
        "native": native_results.NativeResult.model_json_schema(),
        "member": science.Member.model_json_schema(),
        "metric": science.Metric.model_json_schema(),
        "gpu": gpu_record.TiltSummary.model_json_schema(),
    }
    roots = {r.id: r for r in data.roots}
    assert roots["native"].formats == ("wedge.native-result/1",)
    assert roots["task"].formats == ("wedge.catalog/1",)
    assert roots["fit"].formats == ()  # Original global-fit.json has no format key.
    assert set(roots["member"].formats) == {"wedge.series/1", "wedge.series/2"}
    owners = {p.profile: p for p in data.profiles}
    for group in data.families:
        for key in group.profiles:
            profile = owners[key]
            versions = {v.path: v.format for v in group.versions}
            if profile.surface == "native":
                assert profile.report_format
                assert (
                    versions.setdefault("report", profile.report_format)
                    == profile.report_format
                )
            if profile.details_format:
                assert (
                    versions.setdefault("report.details", profile.details_format)
                    == profile.details_format
                )
            for tag in versions:
                assert _walk(schemas["native"], tag, versions)
            for row in data.fields:
                if row.family != group.id:
                    continue
                path, root = row.path, group.root
                if root in ("fit", "task"):
                    # The original results use dictionaries. Only their
                    # Metric and GPU objects have corresponding typed schemas.
                    if "metrics[*]." in path:
                        root, path = "metric", path.split("metrics[*].")[1]
                    elif ".gpu." in path:
                        root, path = "gpu", path.split(".gpu.")[1]
                    else:
                        continue
                leaves = _walk(schemas[root], path, versions)
                if all(item.get("type") == "null" for item in leaves):
                    assert row.kind == "placeholder"
                if row.name:
                    for sibling in ("name", "unit"):
                        assert _walk(
                            schemas[root],
                            path.removesuffix("value") + sibling,
                            versions,
                        )


def test_strict_detached_report_and_invalid_field_ids():
    field = "relion-optics.estimates.reported_phase_deg"
    one = backend_quality.discover(field=field)
    assert {v.profile for v in one.profiles} == {"relion.ctffind", "relion.ctffind5"}
    assert one.fields[0] is not backend_quality.discover(field=field).fields[0]
    assert (
        backend_quality.QualityReport.model_validate_json(one.model_dump_json()) == one
    )
    with pytest.raises(ValidationError):
        one.fields[0].unit = "radians"
    for change in (
        {"unit": ""},
        {"kind": "guessed"},
        {"family": "missing"},
        {"path": "views[?].phase"},
    ):
        invalid = one.model_dump(mode="json")
        invalid["fields"][0].update(change)
        with pytest.raises(ValidationError):
            backend_quality.QualityReport.model_validate_json(json.dumps(invalid))
    with pytest.raises(ValueError, match="unknown QC profile"):
        backend_quality.discover("relion.typo")
    with pytest.raises(ValueError, match="unknown QC field"):
        backend_quality.discover(field="reported_phase_deg")
    with pytest.raises(ValueError, match="does not apply"):
        backend_quality.discover("imod.tilt", field=field)


@pytest.mark.parametrize(
    ("profile", "state"),
    [("imod.bead", "unverified"), ("relion.native-gpu", "unsupported")],
)
def test_unavailable_profiles_and_diagnostics(profile, state):
    result = backend_quality.discover(profile)
    assert not result.count and not result.fields and not result.profiles
    assert result.unavailable[0].state == state
    assert state in backend_quality.help_text(result)
    gaps = {v.route: v for v in backend_quality.discover().unavailable}
    assert gaps["RELION through MotionCor2"].state == "worker evidence unavailable"
    assert gaps["WarpTools through AreTomo2"].state == "diagnostic only"


def test_relion_motion_step_lengths_in_original_pixels():
    # The selected points move by (3,4) then (0,-2). Dose at the later
    # endpoint exactly equals the early cutoff on the first step.
    model = relion_motion.Model(
        xy=(40, 32),
        first_frame=2,
        fitting_bin=2,
        global_xy_px=(None, (0.0, 0.0), (3.0, 4.0), (3.0, 2.0)),
        coefficients=(),
        patches=(),
        hot_pixels=(),
        fit_rmsd_px=None,
        global_iteration_rmsd_px=(0.25,),
    )
    doses = (1.0, 2.0, 3.0, 4.0)
    pixels = relion_motion._distances(model, doses, 3.0, 1.0)
    physical = relion_motion._distances(model, doses, 3.0, 1.75)
    assert (pixels.total, pixels.early, pixels.late) == (7.0, 5.0, 2.0)
    assert (physical.total, physical.early, physical.late) == (12.25, 8.75, 3.5)
    assert model.correction_px(3, 11.0, 9.0) == (3.0, 4.0)
    with pytest.raises(ValueError, match="no motion observation"):
        model.correction_px(1, 11.0, 9.0)
    for suffix in ("total", "early", "late"):
        prefix = "relion-motion.movies."
        raw = lookup("relion.motion", prefix + "native_accum_motion." + suffix)
        px = lookup("relion.motion", prefix + "global_path_px." + suffix)
        angstrom = lookup("relion.motion", prefix + "global_path_A." + suffix)
        assert raw.kind == "raw" and raw.unit == px.unit == "detector px"
        assert "_rlnAccumMotion" in raw.source and "Å" in raw.definition
        assert px.kind == angstrom.kind == "derived" and angstrom.unit == "Å"
        assert "calibration.pitch_A" in angstrom.source
    # Historical native text uses six decimal places. A roundoff allowance
    # of half the last printed unit excludes the factor-of-two wrong pitch.
    assert abs(7.425075 - 7.4250749175734) < 0.5e-6
    assert 2 * 7.4250749175734 == 14.8501498351468


def test_ctffind_worker_phase_and_disabled_tilt():
    raw = lookup("relion.ctffind5", "relion-optics.estimates.fit.phase_rad")
    star = lookup("relion.ctffind5", "relion-optics.estimates.reported_phase_deg")
    assert raw.unit == "rad" and star.unit == "°"
    assert "180/π" in star.source and "Null" in star.condition
    text = (
        "# Output from CTFFind version 5.0.2, test\n"
        "# Input file: view.mrc ; Number of micrographs: 1\n"
        "#\n#\n# Columns: image, fit and disabled columns\n"
        "1 24000 22000 30 0.466521 0.5 inf 0 0 0\n"
    )
    fit = relion_ctf._fit(text, "view.mrc", True, "5.0.2")
    # The STAR column was rounded to six places in the saved example.
    assert abs(math.degrees(fit.phase_rad) - 26.729684) < 0.5e-6
    assert fit.resolution_A is None
    assert fit.directional_A(30.0) == 24000 and fit.directional_A(120.0) == 22000
    key = "relion-optics5-disabled.estimates.fit.raw_tilt_deg"
    assert lookup("relion.ctffind5", key).kind == "placeholder"
    with pytest.raises(ValueError, match="does not apply"):
        backend_quality.discover("relion.ctffind", field=key)
    with pytest.raises(ValueError, match="unexpected additional phase"):
        relion_ctf._fit(text, "view.mrc", False, "5.0.2")


def test_warp_motion_knots_and_dose_after_a_skipped_frame():
    motion = warp_frames.Motion(
        global_x=warp_optics.Grid(xyz=(1, 1, 2), values=(-2.0, 2.0)),
        global_y=warp_optics.Grid(xyz=(1, 1, 2), values=(3.0, -3.0)),
        local_x=warp_optics.Grid(xyz=(1, 1, 1), values=(1.0,)),
        local_y=warp_optics.Grid(xyz=(1, 1, 1), values=(-1.0,)),
        frames=3,
        early_mean_A=math.sqrt(13),
        max_sample_error_A=0.0,
        samples=Asset(path="motion.json", sha256="0" * 64),
    )
    assert motion.track_A(0.25, 0.75) == ((-1.0, 2.0), (1.0, -1.0), (3.0, -4.0))
    assert lookup("warp.film", "warp-motion.report.motion.global_x.values").unit == "Å"
    spec = warp_frames.FrameSpec(
        name="movie.mrc",
        xy=(32, 48),
        frames=4,
        pitch_A=2.0,
        prior_e_A2=42.0,
        exposure_e_A2=24.0,
        native_exposure=-6.0,
    )
    export = warp_frames.ExportPlan(
        full=True,
        halves=True,
        skip_first=1,
        skip_last=1,
        thumbnails=None,
        highpass_A=None,
    )
    first, second, third, last = warp_frames._ledger(spec, export)
    assert first.retained is last.retained is None
    assert second.prior_e_A2 == 48.0 and second.half == "even" and third.half == "odd"
    assert second.bfactor_A2 == -27.0 and third.bfactor_A2 == -45.0
    assert second.transfer(0.25) == math.exp(-27 / 64)
    assert (
        lookup("warp.export", "warp-exposure.report.plan.ledger.bfactor_A2").unit
        == "Å²"
    )
    with pytest.raises(ValueError, match="not exported"):
        first.transfer(0.25)


def test_native_and_inherited_residual_populations():
    fit = imod_beads.Fit(
        views=5,
        variables=3,
        markers=12,
        points=60,
        mean_nm=1.0,
        sd_nm=0.2,
        weighted_mean_nm=None,
    )
    assert fit.weighted_mean_nm is None
    key = "imod-tracking.qc.global_fit."
    assert "Unweighted" in lookup("imod.beadtrack", key + "mean_nm").definition
    assert "robust" in lookup("imod.beadtrack", key + "weighted_mean_nm").condition
    for surface in ("fit", "task", "member"):
        ordinary = lookup("imod.patch", f"inherited-patch-{surface}.mean_residual")
        assert ordinary.name == "mean residual" and ordinary.path.endswith(
            "metrics[*].value"
        )
        assert ordinary.unit == "nm" and ordinary.kind == "derived"
    robust = lookup("warp.etomo-fiducials", "warp-etomo.etomo.quality.weighted_mean_nm")
    assert robust.unit == "nm" and robust.kind == "raw"
    assert (
        lookup("warp.etomo-patches", "warp-etomo.etomo.quality.residuals.mean_px").unit
        == "px"
    )


def test_aretomo_frame_direction_participation_and_worker():
    view = aretomo_fit.View(
        sec=2,
        compact=1,
        rank=0,
        angle_deg=4.0,
        axis_deg=30.0,
        shift_px=(5.0, -3.0),
        patches=(
            aretomo_fit.Patch(
                index=0, center_px=(0.0, 0.0), shift_px=(2.0, 1.0), good=1.0
            ),
            aretomo_fit.Patch(
                index=1, center_px=(0.0, 0.0), shift_px=(20.0, 10.0), good=0.0
            ),
        ),
    )
    # A positive 30° rotation maps (2,0) to (sqrt(3),1). Add the
    # valid local correction in raw axes and then the raw global shift.
    assert view.raw_px((512, 512), (2.0, 0.0)) == pytest.approx(
        (math.sqrt(3) + 7.0, -1.0), abs=1e-12, rel=0
    )
    initial = lookup(
        "aretomo3.reconstruct",
        "aretomo-participation.geometry.initial_backprojection_secs",
    )
    updates = lookup("aretomo3.reconstruct", "aretomo-participation.geometry.sart_secs")
    assert initial.path != updates.path
    assert "SART" in updates.definition and "initial" in initial.definition
    assert lookup("aretomo3.fit", "aretomo-optics.optics.correction").kind == "context"
    assert (
        lookup("warp.aretomo3", "warp-aretomo3.child.session_pitch_A").kind
        == "placeholder"
    )
    assert lookup("warp.aretomo3", "warp-aretomo3.child.loaded_pitch_A").unit == "Å/px"
    assert (
        "AreTomo3 2.2.2" in backend_quality.discover("warp.aretomo3").profiles[0].actual
    )
    assert (
        "AreTomo2 1.1.2"
        in backend_quality.discover("relion.aretomo2").profiles[0].actual
    )
