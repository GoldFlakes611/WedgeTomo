"""Physical Warp CTF and hand controls, independent of native installation."""

import math
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_warp import focus_doc, grid
from test_warp_frames import params, raster

from wedgetomo import warp_optics as wo
from wedgetomo.backend_settings import Settings
from wedgetomo.measured import Asset


def native_grid(doc, name, shape, values):
    q = grid(doc, name, *values)
    nx, ny, nz = shape
    q.attrib.update(Width=str(nx), Height=str(ny), Depth=str(nz))
    for i, e in enumerate(q):
        e.attrib.update(X=str(i % nx), Y=str((i // nx) % ny), Z=str(i // (nx * ny)))
    q[:] = q[::-1]
    return q


def test_natural_interpolator_uses_x_fastest_and_all_axes():
    doc = ET.Element("Movie")
    node = native_grid(
        doc,
        "CTF",
        (2, 2, 3),
        [100 * z + 2 * y + x for z in (0, 4, 0) for y in (0, 1) for x in (0, 1)],
    )
    g = wo.grid(doc, "CTF", (2, 2, 3))
    # Natural through (0,4,0) evaluates as 6t−2t³ on the first interval.
    assert g.at(0.25, 0.75, 0.25) == pytest.approx(275 + 1.75)
    assert g.at(0.25, 0.75, 0.75) == pytest.approx(275 + 1.75)
    assert g.at(1.0, 1.0, 1.0) == 3.0
    with pytest.raises(ValueError):
        g.at(-0.01, 0.5, 0.6)
    node[0].attrib.update(node[1].attrib)
    with pytest.raises(ValueError, match="duplicate"):
        wo.grid(doc, "CTF")


def test_off_knot_local_motion_on_a_nonsquare_grid():
    # A time-varying affine field is exact under natural interpolation.
    def f(x, y, t):
        return 2.1 + (x - 0.4) * (t - 0.5) + y - 1.7 * t

    values = tuple(
        f(i, j / 2, k / 3) for k in range(4) for j in range(3) for i in range(2)
    )
    g = wo.Grid(xyz=(2, 3, 4), values=values)
    for p in ((0.133, 0.706, 0.43), (0.847, 0.326, 0.25), (0.99, 0.01, 0.9)):
        assert g.at(*p) == pytest.approx(f(*p))
    with pytest.raises(ValueError):
        wo.Grid(xyz=(2, 3, 4), values=values[:-1])


@pytest.mark.parametrize(
    ("difference", "angle"), [(-0.5, -59.0), (0.5, 31.0), (0.5, 211.0)]
)
def test_physical_axes_phase_and_signed_spatial_fit(tmp_path, difference, angle):
    d = focus_doc(difference, angle)
    d.remove(d.find("GridCTF"))
    native_grid(d, "CTF", (2, 2, 1), (1.9, 2.0, 2.2, 2.3))
    grid(d, "CTFCs", 0)
    ET.SubElement(d, "SimulatedScale").text = "0.125|1;0.25|2"
    params(
        d,
        "OptionsCTF",
        Window=512,
        RangeMin=4 / 30,
        RangeMax=0.4,
        Voltage=300,
        Cs=2.7,
        Amplitude=0.07,
        DoPhase=True,
        UseMovieSum=False,
        ZMin=0.5,
        ZMax=5,
    )
    image = tmp_path / "proc/powerspectrum/v.mrc"
    raster(image, np.indices((256, 512))[1], 1.0, half=False)
    profile = wo.Optics(
        window=512,
        range_low_A=30.0,
        range_high_A=10.0,
        voltage_kv=300,
        cs_mm=2.7,
        amplitude=0.07,
        fit_phase=True,
        use_sum=False,
        defocus_min_um=0.5,
        defocus_max_um=5.0,
    )

    def read():
        return wo.read_frame(
            tmp_path,
            stem="v",
            doc=d,
            profile=profile,
            pitch_A=2.0,
            effective_grid=(2, 2, 1),
            input_kind="individual",
        )

    model = read()
    assert wo.FrameModel.model_validate_json(model.model_dump_json()) == model
    center = model.at(0.5, 0.5)
    assert center.principal_A == pytest.approx((23500.0, 18500.0))
    assert center.major_deg == 31
    assert center.directional_A(31) == pytest.approx(23500)
    assert center.directional_A(121) == pytest.approx(18500)
    assert center.phase_rad == pytest.approx(0.15 * math.pi)
    assert model.at(0.25, 0.75).mean_um == pytest.approx(2.15)
    assert model.spectrum.resolution_A == 6.3
    d.find("GridCTF/Node").set("Value", "12")
    with pytest.raises(ValueError, match="aggregate"):
        read()


def tilt_spec():
    rows = []
    for i, (theta, axis, rank) in enumerate(
        zip(
            (-50.0, -28.0, 0.0, 10.0, 31.0, 46.0),
            (30.0, 32.0, 34.0, 35.0, 40.0, 43.0),
            (6, 4, 0, 1, 3, 5),
            strict=True,
        )
    ):
        rows.append(
            wo.TiltRow(
                id=f"t{i}",
                name=f"v{i:04}.mrc",
                angle=theta,
                axis=axis,
                prior=rank * 1.5,
                dose=1.5,
                acquisition=rank,
            )
        )
    return wo.TiltSpec(
        name="S4.tomostar", size=(2304, 2304, 128), pitch_A=2.0, rows=tuple(rows)
    )


def seeds(spec):
    out = []
    for r in spec.rows:
        a = math.radians(r.angle)
        b = math.radians(r.axis)
        # Analytic normal and offset in detector coordinates.
        vals = tuple(
            2.1 + 1.0e-4 * 2304 * math.tan(a) * (x * math.cos(b) + y * math.sin(b))
            for y in (-1, 1)
            for x in (-1, 1)
        )
        out.append(
            wo.Seed(
                id=r.id,
                mean_um=2.1,
                defocus_um=wo.Grid(xyz=(2, 2, 1), values=vals),
                xml=Asset(path=r.name + ".xml", sha256="a" * 64),
            )
        )
    return tuple(out)


def test_hand_reports_native_first_y_and_unbiased_diagnostic():
    spec = tilt_spec()
    sources = seeds(spec)
    first = spec.rows[0]
    y_first = math.cos(math.radians(first.angle)) * math.sin(math.radians(first.axis))
    expected = []
    observed = []
    for r in spec.rows:
        t, b = map(math.radians, (r.angle, r.axis))
        expected.append(4608 * math.sin(t))
        observed.append(
            4608
            * math.tan(t)
            * (math.cos(t) * math.cos(b) ** 2 + y_first * math.sin(b))
        )
    corr = np.corrcoef(observed, expected)[0, 1]
    assert corr < 0.999
    for relative, sign in ((False, 1), (True, -1)):
        result = wo.hand(
            spec, sources, relative=relative, printed=round(sign * float(corr), 3)
        )
        assert result.projected_gradient_A == pytest.approx(expected)
        assert result.native_gradient_A == pytest.approx(observed)
        assert result.native_correlation == pytest.approx(sign * corr)
        assert result.projected_correlation == pytest.approx(sign)
    with pytest.raises(ValueError, match="inconsistent"):
        wo.hand(spec, sources, relative=False, printed=-1.0)
    with pytest.raises(ValueError, match="missing"):
        wo.hand(spec, sources[::-1], relative=False, printed=1.0)


def test_tilt_dose_knots_order_omission_and_region_counts():
    spec = tilt_spec()
    phases = wo.Grid(
        xyz=(1, 1, 6), values=tuple(0.15 * r.prior / 9.0 for r in spec.rows)
    )
    assert wo._phase_knots(spec, phases) == pytest.approx((0.0, 0.15))
    unordered = phases.model_copy(update={"values": tuple(sorted(phases.values))})
    with pytest.raises(ValueError, match="dose"):
        wo._phase_knots(spec, unordered)
    assert spec.regions_xy == (2, 2)
    assert spec.model_copy(update={"size": (1536, 3072, 128)}).regions_xy == (1, 3)
    rows = spec.rows
    for field, value in (
        ("acquisition", 1),
        ("id", "t1"),
        ("name", "v0001.mrc"),
        ("prior", 0.0),
    ):
        with pytest.raises(ValueError):
            wo.TiltSpec.model_validate(
                {
                    **spec.model_dump(),
                    "rows": (rows[0].model_copy(update={field: value}), *rows[1:]),
                }
            )


def test_tilt_ctf_requires_active_views_and_useful_band():
    spec = tilt_spec()

    def command(**kwargs):
        return Settings(
            format="wedge.native-settings/1",
            package="WarpTools",
            tool="ts_ctf",
            build="2.0.0dev41",
            parameters={"settings": "tilt.settings", **kwargs},
        )

    q = wo.plan_tilt(spec, command(range_high=10, fit_phase=True, auto_hand=1))
    assert q.passes == 2 and q.requires_local and q.fit.fit_phase
    assert wo.TiltPlan.model_validate_json(q.model_dump_json()) == q
    with pytest.raises(ValueError, match="Nyquist"):
        wo.plan_tilt(spec, command(range_high=4))
    first = spec.rows[0].model_copy(update={"active": False})
    disabled = spec.model_copy(update={"rows": (first, *spec.rows[1:])})
    with pytest.raises(ValueError, match="excluded"):
        wo.plan_tilt(disabled, command(range_high=10))


def test_signed_ray_plane_model_and_unknown_view():
    spec = tilt_spec()
    focus = wo.Focus(mean_um=2.1, delta_um=0.5, angle_deg=31.0, phase_pi=0.15)
    curve = tuple((i / 128, i**2) for i in range(64))
    scale = ((0.0, 1.0), (0.5, 2.0))
    profile = wo.Optics(
        window=128,
        range_low_A=30.0,
        range_high_A=10.0,
        voltage_kv=300,
        cs_mm=2.7,
        amplitude=0.07,
        fit_phase=True,
        use_sum=False,
        defocus_min_um=0.5,
        defocus_max_um=5.0,
    )

    def constant(x):
        return wo.Grid(xyz=(1, 1, 6), values=(x,) * 6)

    model = wo.TiltModel(
        settings=profile,
        inverted=False,
        plane_normal=(0.0, 0.0, 1.0),
        global_estimate=focus,
        means_um=constant(2.1),
        deltas_um=constant(0.5),
        azimuth_deg=constant(31.0),
        phase_pi=constant(0.15),
        fitted_phase_knots_pi=(0.15, 0.15),
        views=tuple(
            wo.TiltView(id=r.id, center=focus, radial=curve, simulated_scale=scale)
            for r in spec.rows
        ),
        spectrum=wo.Spectrum(
            radial=curve,
            simulated_scale=scale,
            resolution_A=8.0,
            display=Asset(path="s.mrc", sha256="1" * 64),
        ),
    )
    assert wo.TiltModel.model_validate_json(model.model_dump_json()) == model
    for row in spec.rows:
        th, ax = map(math.radians, (row.angle, row.axis))
        delta = 4608 * math.tan(th) * (0.25 * math.cos(ax) - 0.19 * math.sin(ax))
        for inv, sign in ((False, 1), (True, -1)):
            p = model.model_copy(update={"inverted": inv})
            assert p.at(spec, row.id, 0.75, 0.31).principal_A == pytest.approx(
                (23500 + sign * delta, 18500 + sign * delta)
            )
    with pytest.raises(ValueError):
        model.at(spec, "missing", 0.5, 0.5)
    with pytest.raises(ValueError):
        model.at(spec, "t0", -1.0, 0.5)
