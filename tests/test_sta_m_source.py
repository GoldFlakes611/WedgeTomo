"""Synthetic Warp → M associations, native effective settings and return limits."""

from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
from test_sta_m import example
from test_sta_warp import fixture

from wedgetomo import selections, sta_devices, sta_files, sta_m_adjust, sta_m_tables
from wedgetomo import sta_m_native as native
from wedgetomo import sta_m_optics as optics
from wedgetomo import sta_m_return as transfer
from wedgetomo import sta_m_state as model
from wedgetomo import sta_relion as relion


def series(tmp_path):
    warp = fixture(tmp_path)
    rows = tuple(
        t.model_copy(
            update=dict(mean_um=2.0, split_um=0.1, azimuth_deg=15.0, phase_pi=0.25)
        )
        for t in warp.geometry.rows
    )
    return warp.model_copy(
        update=dict(geometry=warp.geometry.model_copy(update=dict(rows=rows)))
    )


def projection_rows():
    for i, (c, s, scale) in enumerate(
        [(1, 0, 1), (0.8660254, -0.5, 0.0000866), (0.8660254, 0.5, 0.866)]
    ):
        yield dict(
            TomoProjX=f"[{c},0,{s},0]",
            TomoProjY="[0,1,0,0]",
            TomoProjZ=f"[{-s},0,{c},0]",
            TomoProjW="[0,0,0,1]",
            DefocusU=20500,
            DefocusV=19500,
            DefocusAngle=15,
            PhaseShift=45,
            MicrographPreExposure=i * 3,
            CtfScalefactor=scale,
        )


def test_relion_virtual_stack_and_reopened_tilts(tmp_path):
    warp = series(tmp_path)
    path = tmp_path / "virtual.star"

    def check(rows, **change):
        info = dict(
            TomoFrameCount=len(rows),
            TomoHand=1,
            TomoName="TS_1.tomostar",
            TomoTiltSeriesPixelSize=4,
        )
        info.update(change)
        path.write_bytes(
            relion.loop("global", [info]) + relion.loop("TS_1.tomostar", rows)
        )
        sta_m_tables.check_tilts(path, "TS_1", warp.geometry, 4.0)

    good = list(projection_rows())
    check(good)
    for bad in [good[:2], good[::-1]]:
        with pytest.raises(ValueError):
            check(bad)
    for change in [dict(TomoHand=-1), dict(TomoTiltSeriesPixelSize=2)]:
        with pytest.raises(ValueError):
            check(good, **change)
    for change in [
        dict(DefocusU=2.05),
        dict(PhaseShift=0.25),
        dict(CtfScalefactor=0.75),
        dict(MicrographPreExposure=3),
        dict(TomoProjZ=good[1]["TomoProjZ"]),
    ]:
        with pytest.raises(ValueError):
            check([*good[:2], good[-1] | change])


def xml_source(warp):
    root = ET.Element(
        "TiltSeries",
        DataDirectory="tomostar",
        AreAnglesInverted="False",
        Weight="1",
        Bfactor="0",
        VolumeDimensionsAngstrom="256,192,96",
        LevelAngleX="0",
        LevelAngleY="0",
        MagnificationCorrection="1,0,0,1",
    )
    for key, values in dict(
        MoviePath=[r.source.name for r in warp.geometry.rows],
        UseTilt=[True, False, True],
        Dose=[0, 3, 6],
        Angles=[0, 30, -30],
        AxisAngle=[0] * 3,
        AxisOffsetX=[0] * 3,
        AxisOffsetY=[0] * 3,
    ).items():
        ET.SubElement(root, key).text = "\n".join(map(str, values))
    ctf = ET.SubElement(root, "CTF")
    for key, value in dict(
        Voltage=300,
        Amplitude=0.07,
        Cs=2.7,
        ZernikeCoeffsOdd="0;0",
        ZernikeCoeffsEven="0;0",
    ).items():
        ET.SubElement(ctf, "Param", Name=key, Value=str(value))

    def grid(tag, values):
        field = ET.SubElement(
            root,
            "Grid" + tag,
            Width="1",
            Height="1",
            Depth=str(len(values)),
            MarginX="0",
            MarginY="0",
            MarginZ="0",
        )
        for i, value in enumerate(values):
            ET.SubElement(field, "Node", X="0", Y="0", Z=str(i), Value=str(value))

    for tag, v in dict(
        CTF=2,
        CTFDefocusDelta=0.1,
        CTFDefocusAngle=15,
        CTFPhase=0.25,
        DoseWeights=1,
        DoseBfacs=0,
    ).items():
        grid(tag, [v] * 3)
    for tag in (
        "MovementX",
        "MovementY",
        "VolumeWarpX",
        "VolumeWarpY",
        "VolumeWarpZ",
        "AngleX",
        "AngleY",
        "AngleZ",
        "DoseBfacsDelta",
        "DoseBfacsAngle",
        "LocationBfacs",
        "LocationWeights",
    ):
        grid(tag, [int(tag == "LocationWeights")])
    return root


def test_source_corrections_and_normalization(tmp_path):
    warp = series(tmp_path)
    xml = xml_source(warp)
    path = tmp_path / "TS_1.xml"

    def inspect():
        ET.ElementTree(xml).write(path)
        return optics.inspect(path, warp)

    assert inspect()[0] == ()
    assert sta_m_adjust.weights(path, 3, "items") == dict(
        scope="items", scale=[1.0], bfactor_A2=[0.0]
    )
    xml.find("GridCTF")[1].set("Value", "2.5")
    assert inspect()[0] == ("defocus",)
    xml.find("GridMovementX")[0].set("Value", "0.25")
    xml.find("GridAngleZ")[0].set("Value", "-1.25")
    xml.find("GridDoseBfacs")[1].set("Value", "-2")
    xml.find("GridDoseWeights")[2].set("Value", "0.75")
    xml.find("CTF/Param[@Name='ZernikeCoeffsOdd']").set("Value", "0;0.015")
    xml.set("MagnificationCorrection", "1,0.01,0,1")
    changed, stats = inspect()
    assert set(changed) == {
        "defocus",
        "image warp",
        "stage angles",
        "tilt weights",
        "Zernike aberrations",
        "magnification",
    }
    assert stats["grids"]["AngleZ"]["minimum"] == -1.25
    assert sta_m_adjust.weights(path, 3, "frames") == dict(
        scope="frames", scale=[1, 1, 0.75], bfactor_A2=[0, -2, 0]
    )
    xml.find("GridDoseWeights")[0].set("Value", "1.5")
    inspect()
    with pytest.raises(ValueError, match="normaliz"):
        sta_m_adjust.weights(path, 3, "frames")
    xml.set("Weight", "0.5")
    inspect()
    with pytest.raises(ValueError, match="normaliz"):
        sta_m_adjust.weights(path, 3, "items")


def test_bad_source_associations(tmp_path):
    warp = series(tmp_path)
    path = tmp_path / "TS_1.xml"
    for node, field, value in [
        (".", "AreAnglesInverted", "True"),
        (".", "MagnificationCorrection", "-1,0,0,1"),
        (".", "VolumeDimensionsAngstrom", "128,96,48"),
        ("UseTilt", None, "True\nTrue\nTrue"),
        ("Dose", None, "3\n0\n6"),
        ("MoviePath", None, "other\nmovie2\nmovie3"),
        ("GridDoseWeights/Node", "Value", "-0.1"),
        ("GridMovementY/Node", "X", "2"),
        ("GridAngleZ", "Depth", "2"),
        ("GridCTF/Node", "Z", "1"),
    ]:
        xml = xml_source(warp)
        if field:
            xml.find(node).set(field, value)
        else:
            xml.find(node).text = value
        ET.ElementTree(xml).write(path)
        with pytest.raises(ValueError):
            optics.inspect(path, warp)


def test_time_is_dose_not_row_or_rank(tmp_path):
    path = tmp_path / "trajectory.xml"

    def write(*values):
        dose = "\n".join(map(str, values))
        path.write_text(f"<TiltSeries><Dose>{dose}</Dose></TiltSeries>")

    write(6.5, 2, 4, 10)
    assert optics.dose_fractions(path, 4) == (0.5625, 0, 0.25, 1)
    for wrong in [(2, 2, 2, 2), (1, -1, 3, 4), (1, 2, 3)]:
        write(*wrong)
        with pytest.raises(ValueError):
            optics.dose_fractions(path, 4)


def test_population_links(tmp_path):
    source = model.Source(
        name="tilts",
        guid="e5c82be7-1000-4444-a111-bbbbbbbbbbbb",
        version="1",
        key="src",
        warp="b" * 32,
        revision="c" * 32,
    )
    state = model.State(
        name="pilot",
        series="TS_1",
        source=source,
        tree=sta_files.Tree(files={}),
        history=("m-source",),
        next_operations=("m-species",),
    )
    path = tmp_path / state.path
    path.parent.mkdir()

    def check(*links):
        path.write_text(
            '<Population><Param Name="Name" Value="pilot"/><Sources>'
            + "".join(links)
            + "</Sources><Species/></Population>"
        )
        return model.population(tmp_path, state, source.name)

    link = f'<Source GUID="{source.guid}" Path="../tilt/tilts.source"/>'
    assert check(link) == (source.guid, "")
    for invalid in [
        (),
        (link, link),
        (link.replace("tilts.source", "other.source"),),
        (link.replace("e5c82", "a9e00"),),
    ]:
        with pytest.raises(ValueError):
            check(*invalid)


def test_selected_particles_retain_required_source(monkeypatch, tmp_path):
    _, parent = example()
    key = next(iter(parent.rows))
    revision = "b" * 32
    parent.m_sources = dict.fromkeys(parent.rows, revision)
    selection = selections.decide(
        {revision: parent}, selections.Edit(reason="test", ids=(key,))
    ).selection
    child = selections.resolve(
        "c" * 32, selections.Population(selection=selection), {revision: parent}
    )
    assert child.m_sources == {key: revision}
    state = SimpleNamespace(
        source=SimpleNamespace(warp="d" * 32, corrections=()),
        species=SimpleNamespace(samples=1),
        trajectories={},
        particles=parent,
        series="series_A",
    )
    monkeypatch.setattr(model, "load", lambda root, rev: state)
    transfer.check_extraction(tmp_path, child, {"series_A": "d" * 32})
    state.source.corrections = ("defocus",)
    with pytest.raises(ValueError, match="stale particle source"):
        transfer.check_extraction(tmp_path, child, "d" * 32)
    for field in (
        "tilt weights",
        "phase",
        "stage angles",
        "magnification",
        "image warp",
        "Zernike aberrations",
    ):
        state.source.corrections = (field,)
        with pytest.raises(ValueError, match=field):
            transfer.check_extraction(tmp_path, child, "d" * 32)
    state.species.samples = 2
    with pytest.raises(ValueError, match="trajectories"):
        transfer.check_extraction(tmp_path, child, "d" * 32)


def test_effective_worker_settings():
    spec = native.Refine(
        devices=sta_devices.Request(),
        iterations=1,
        first_iteration_fraction=0.758,
        image_warp=(6, 4),
        particles=True,
        ctf_batch=4,
        ctf_min_resolution_A=30.0,
        defocus=True,
        exhaustive=True,
    )
    effective = dict(
        NIterations=1,
        BatchSize=4,
        MinParticlesPerItem=1,
        InitialResolutionPercent=75,
        UseHostMemory=False,
        DoImageWarp=True,
        DoVolumeWarp=False,
        DoAxisAngles=False,
        DoParticlePoses=True,
        DoMagnification=False,
        DoDefocus=True,
        DoAstigmatismAngle=True,
        DoAstigmatismDelta=True,
        DoDefocusGridSearch=True,
        DoCs=False,
        DoZernike13=False,
        DoZernike5=False,
        DoZernike2=False,
        DoZernike4=False,
        DoDoming=False,
        DoTiltMovies=False,
        DoPhaseShift=False,
        ImageWarpWidth=6,
        ImageWarpHeight=4,
        BFactorWeightingThreshold=0.05,
        MinimumCTFRefinementResolution=30.0,
    )
    spec.check(effective)
    for change in [
        dict(DoDefocus=False),
        dict(DoAxisAngles=True),
        dict(InitialResolutionPercent=76),
        dict(ImageWarpWidth=4),
        dict(MinimumCTFRefinementResolution=8.0),
    ]:
        with pytest.raises(ValueError, match="settings"):
            spec.check(effective | change)


def test_full_observation_history_before_reopening_m_source(tmp_path):
    from wedgetomo import sta_m_species

    warp = series(tmp_path)
    _, selected = example()
    pin = "d" * 32
    source = SimpleNamespace(warp=pin, corrections=())
    optics = dict(
        Voltage="300",
        SphericalAberration="2.7",
        AmplitudeContrast="0.07",
        CtfDataAreCtfPremultiplied="1",
        ImageDimensionality="2",
        OpticsGroup="1",
    )
    files = {}
    entries = {}
    for uid, particle in selected.rows.items():
        name = uid + ".mrcs"
        files[name] = sta_files.File(
            revision=pin, role=uid, kind="image", sha256=uid * 2, size=4096
        )
        row = dict(
            TomoName="TS_1.tomostar",
            ParticleName=uid,
            OpticsGroup="1",
            RandomSubset=str(particle.half),
            TomoVisibleFrames="[1,1,1]",
        )
        for keys, vals in [
            (relion.COORD, particle.xyz_A),
            (relion.LOCAL, particle.pose.subtomogram_deg),
            (relion.ANGLES, particle.pose.angles_deg),
            (relion.ORIGIN, particle.pose.origin_A),
        ]:
            row.update(zip(keys, map(str, vals), strict=True))
        entries[uid] = relion.Entry(
            particle=uid, native_id=uid, row=row, image=name, visible=(True,) * 3
        )
    tree = sta_files.Tree(files=files)
    for uid, particle in selected.rows.items():
        selected.rows[uid] = particle.model_copy(
            update=dict(image=entries[uid].record(tree, "warp-stack2d"))
        )
    fit = relion.Dataset(
        tree=tree,
        origin="test",
        frames={warp.series: warp.frame},
        provenance=dict(series=pin, warp_registration=True),
        representation="warp-stack2d",
        tomograms="virtual.star",
        particle_file="poses.star",
        optimisation_set="fit.star",
        optics=(optics,),
        entries=entries,
    )
    with pytest.raises(ValueError, match="excluded"):
        sta_m_species.check_fit(
            fit,
            warp.model_copy(update=dict(enabled=(True, False, True))),
            source,
            selected,
        )
    warp = warp.model_copy(update=dict(enabled=(True,) * 3))
    assert sta_m_species.check_fit(fit, warp, source, selected) == [
        "poses.star",
        "fit.star",
        "virtual.star",
    ]
    with pytest.raises(ValueError, match="motion"):
        sta_m_species.check_fit(
            fit.model_copy(update=dict(motion="motion.star")), warp, source, selected
        )
    key = next(iter(entries))
    for vector in ("[1,1]", "[1,0,1]", "[1,1,1,1]"):
        entry = entries[key]
        shortened = entry.model_copy(
            update=dict(
                row=entry.row | dict(TomoVisibleFrames=vector),
                visible=relion.visibility(vector),
            )
        )
        with pytest.raises(ValueError, match="fully visible"):
            sta_m_species.check_fit(
                fit.model_copy(update=dict(entries=entries | {key: shortened})),
                warp,
                source,
                selected,
            )
