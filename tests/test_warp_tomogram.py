"""Portable Warp tomogram checks using mathematical samples and tiny MRCs."""

import hashlib
import json
import struct
import zipfile
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_stage4_geometry import RANKS, THETA, specimen
from test_warp import grid
from test_warp_frames import raster

from wedgetomo import pixelio, processing, science, storage, ts_plan
from wedgetomo import warp_tomogram as t
from wedgetomo.measured import Asset


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"halfmap": "frames"},
        {"halfmap": "tilts", "deconv": True, "deconv_highpass": 200.0},
        {"invert": True, "normalize": False},
        {"subvolume_size": 32, "subvolume_padding": 2},
        {"angpix": 8.0, "keep_full_voxels": True},
    ],
)
def test_explicit_native_controls_and_flat_settings(params):
    p = t.Options.model_validate(params)
    raw = p.model_dump(mode="json")
    assert t.Options.model_validate(raw) == p
    assert {x.name for x in processing._values(raw)} == set(raw)
    target = p.sampling(4, 31)
    argv = t._manager(p, target)
    assert argv[0] == "ts_reconstruct"
    assert float(argv[argv.index("--angpix") + 1]) == target
    assert "--external_provisioner" in argv and "--dont_overwrite" not in argv
    assert ("--dont_invert" in argv) != p.invert
    assert ("--dont_normalize" in argv) != p.normalize
    assert ("--halfmap_frames" in argv) == (p.halfmap == "frames")
    assert ("--halfmap_tilts" in argv) == (p.halfmap == "tilts")
    assert ("--keep_full_voxels" in argv) == p.keep_full_voxels
    assert ("--deconv" in argv) == p.deconv
    if p.deconv:
        assert p.roles == ("full", "deconv", "odd", "even", "ctf")
        assert float(argv[argv.index("--deconv_highpass") + 1]) == 200.0
    else:
        assert "--deconv_strength" not in argv
    assert t._shape(4.0, target) == ((512, 512, 128) if target == 4 else (256, 256, 64))


@pytest.mark.parametrize(
    "params",
    [
        {"halfmap": "both"},
        {"deconv_strength": 1.0},
        {"deconv": True, "deconv_highpass": -1.0},
        {"deconv": True, "deconv_falloff": None},
        {"deconv": True, "deconv_strength": float("nan")},
        {"subvolume_size": 32},
        {"subvolume_padding": 3},
        {"invert": "no"},
        {"normalize": 1},
        {"angpix": 0.0},
        {"dont_overwrite": True},
        {"mask": "dirt.tif"},
        {"device_list": [1]},
    ],
)
def test_invalid_or_inactive_setting(params):
    with pytest.raises(ValueError):
        t.Options.model_validate(params)


@pytest.mark.parametrize(
    "target,pitch,count",
    [(5.0, 4.0, 31), (4.0, 4.0, 31), (4.0, 2.0, 31), (8.0, 4.0, 32)],
)
def test_visibility_crop_has_a_bounded_allocation(target, pitch, count):
    with pytest.raises(ValueError):
        t.Options(angpix=target, keep_full_voxels=True).sampling(pitch, count)


def stored_cube(path):
    a = (np.arange(240).reshape(5, 6, 8) * 0.01215 - 0.5).astype("<f2")
    dimensions = a.shape[::-1]
    header = bytearray(1024)
    struct.pack_into("<10i", header, 0, *dimensions, 12, 0, 0, 0, *dimensions)
    struct.pack_into(
        "<6f3i2f", header, 40, 32, 24, 20, 90, 90, 90, 1, 2, 3, a.min(), a.max()
    )
    header[208:216] = b"MAP DA\0\0"
    path.parent.mkdir(parents=True)
    path.write_bytes(header + a.tobytes())
    return a


def test_plane_stream_and_half_precision_extrema(tmp_path):
    path = tmp_path / "proc/reconstruction/S4_4.00Apx.mrc"
    a = stored_cube(path)
    v = t._volume(tmp_path, "full", t.Options(), (8, 6, 5), 4.0, (-14.0, -10.0, -8.0))
    assert v.promoted_sha256 == hashlib.sha256(a.astype("<f4")).hexdigest()
    assert v.asset.sha256 == storage.digest(path)
    assert v.mean == pytest.approx(a.mean(dtype=float))
    assert v.sd == pytest.approx(a.std(dtype=float))
    assert (v.minimum, v.maximum) == (a.min(), a.max())
    assert v.domain == "density" and not v.deconvolved
    assert t.Volume.model_validate_json(v.model_dump_json()) == v


@pytest.mark.parametrize(
    "offset,value",
    [
        (0, struct.pack("<i", 6)),
        (12, struct.pack("<i", 2)),
        (40, struct.pack("<f", 31.0)),
        (64, struct.pack("<i", 2)),
        (76, struct.pack("<f", -5.0)),
        (196, struct.pack("<f", 1.0)),
        (1024, np.float16(np.inf).tobytes()),
        (1025, b""),
    ],
)
def test_invalid_header_extrema_and_samples(tmp_path, offset, value):
    path = tmp_path / "proc/reconstruction/odd/S4_4.00Apx.mrc"
    stored_cube(path)
    with path.open("r+b") as f:
        f.seek(offset)
        if value:
            f.write(value)
        else:
            f.truncate()
    with pytest.raises(ValueError):
        t._volume(
            tmp_path,
            "odd",
            t.Options(halfmap="frames"),
            (8, 6, 5),
            4.0,
            (-14.0, -10.0, -8.0),
        )


def geometry():
    sample = specimen(4.0, 11.0)
    return ts_plan.Series(
        sample.frame,
        sample.axis,
        "mrc",
        tuple(
            v.model_copy(
                update=dict(
                    image=f"avg{v.section}",
                    frames=science.Frames(movie=f"raw{v.section}", count=6),
                )
            )
            for v in sample.views
        ),
    )


def projection_rows(p):
    cfg = geometry()
    doc = ET.Element("TiltSeries")
    n = len(cfg.rows)
    for name, values in dict(
        Angles=[-a for a in THETA],
        AxisAngle=[11] * n,
        AxisOffsetX=range(n),
        AxisOffsetY=range(-n, 0),
        Dose=[2 * (r - 1) for r in RANKS],
    ).items():
        ET.SubElement(doc, name).text = "\n".join(map(str, values))
    for key, value in dict(
        CTF=2.1, CTFDefocusDelta=0.5, CTFDefocusAngle=31, CTFPhase=0
    ).items():
        grid(doc, key, *[value] * n)
    return t._rows(ET.tostring(doc), cfg, p, {v.image: "a" * 64 for v in cfg.rows})


def test_retained_selection_and_ordinal_parity():
    p = t.Options(halfmap="tilts")
    rows = projection_rows(p)
    assert rows[7].source_section == 8 and rows[7].tilt_half == "even"
    assert [r.tilt_deg for r in rows] == list(THETA)
    assert [r.acquisition for r in rows] == list(RANKS)
    assert [r.prior_e_A2 for r in rows] == [2 * (x - 1) for x in RANKS]
    assert [r.movie for r in rows] == [f"v{i:04d}.mrc" for i in range(12) if i != 7]
    assert rows[5].offset_A == (5.0, -6.0)
    assert all(
        v.tilt_half is None for v in projection_rows(t.Options(halfmap="frames"))
    )


def test_half_volume_labels_and_noncentral_physical_origin():
    p = t.Options(halfmap="tilts", angpix=8.0, deconv=True, keep_full_voxels=True)
    cfg = geometry()
    rows = projection_rows(p)
    shape = (256, 256, 64)

    def asset(name):
        return Asset(path=name, sha256="a" * 64)

    md = t.Metadata(
        projections=rows,
        source_pitch_A=4.0,
        target_pitch_A=8.0,
        shape_xyz=shape,
        origin_A=cfg.origin,
        max_offset_error_A=0.0,
        xml=asset("proc/S4.xml"),
        settings=asset("tilt.settings"),
        import_sha256="b" * 64,
        motion_sha256="c" * 64,
        optics_sha256="d" * 64,
    )
    products = tuple(
        t.Volume(
            role=k,
            asset=asset(t._filename(k, 8.0)),
            domain="native Fourier CTF" if k == "ctf" else "density",
            shape_xyz=(129, 256, 256) if k == "ctf" else shape,
            header_pitch_A=8.0,
            origin_A=None if k == "ctf" else cfg.origin,
            deconvolved=k in ("deconv", "odd", "even"),
            promoted_sha256="a" * 64,
            minimum=0.0,
            maximum=2.0,
            mean=1.0,
            sd=0.5,
            zero_count=5,
        )
        for k in p.roles
    )
    worker = t._worker_summary(asset("task.json"), asset("job.log"), p, shape, cfg.ids)
    report = t.TomogramResult(
        view_ids=cfg.ids, controls=p, metadata=md, volumes=products, worker=worker
    )
    assert report.metadata.origin_A == (-1022.0, -1022.0, -254.0)
    assert worker.tile_grid_xyz == (4, 4, 1)
    assert worker.deconv_reference_view == cfg.ids[5]
    assert t.TomogramResult.model_validate_json(report.model_dump_json()) == report
    for key, data in (
        ("volumes", products[:-1]),
        (
            "volumes",
            tuple(
                v.model_copy(update=dict(deconvolved=False)) if v.role == "odd" else v
                for v in products
            ),
        ),
        ("view_ids", cfg.ids[::-1]),
        ("metadata", md.model_copy(update=dict(origin_A=(-1020.0, -1020.0, -252.0)))),
        ("metadata", md.model_copy(update=dict(projections=rows[::-1]))),
        (
            "worker",
            worker.model_copy(update=dict(half_denominator="weighted absolute CTF")),
        ),
    ):
        with pytest.raises(ValueError):
            t.TomogramResult.model_validate(report.model_dump() | {key: data})


@pytest.mark.parametrize(
    "mode", ["identity", "missing", "different", "misordered", "ledger"]
)
def test_frame_halves_use_input_positions_before_exclusion(tmp_path, mode):
    role = "warp-motion.zip"
    path = tmp_path / role
    name = "raw.mrc"
    frame = science.Frames(movie=name, count=4)
    y, x = np.indices((8, 8))
    odd = x + y * 2 + 1.0
    even = x * 3 + y + 2.0
    image = (odd + even).astype("<f4")
    view = SimpleNamespace(
        id="retained",
        section=12,
        exposure="camera",
        frames=frame,
        image="average",
        plane_sha256=pixelio.plane_sha256(image),
    )
    with zipfile.ZipFile(path, "x") as z:
        z.writestr(
            "missing.json" if mode == "ledger" else "inputs.json",
            json.dumps(
                dict(
                    mode="motion",
                    series="s",
                    movie_dose=0,
                    pitch_A=4.0,
                    views=[
                        {},
                        dict(
                            id="different" if mode == "misordered" else view.id,
                            source=name,
                            sha256="b" * 64,
                            frames=4,
                            exposure="camera",
                        ),
                    ],
                )
            ),
        )
        for prefix, array in (("", 4 * image), ("odd/", odd), ("even/", even)):
            if prefix == "odd/" and mode == "missing":
                continue
            if prefix == "even/" and mode == "different":
                array = array * 2
            raster(tmp_path / "scratch.mrc", array, 4.0)
            z.write(tmp_path / "scratch.mrc", "proc/average/" + prefix + "v0001.mrc")
    files = {
        role: science.Resource(
            path=role, role=role, kind="native", sha256=storage.digest(path)
        ),
        name: SimpleNamespace(sha256="b" * 64),
    }
    m = SimpleNamespace(
        series="s", resources=lambda: files, views=(SimpleNamespace(id="omitted"), view)
    )
    ctx = SimpleNamespace(
        root=tmp_path,
        directory=tmp_path,
        check=lambda: None,
        control=lambda n, raw: (tmp_path / n).write_bytes(raw),
    )
    cfg = SimpleNamespace(rows=(view,), pitch=4.0, frame=SimpleNamespace(xy=(8, 8)))
    if mode != "identity":
        with pytest.raises(ValueError):
            t._halves(ctx, m, cfg)
        return
    names = t._halves(ctx, m, cfg)
    assert names == {"data/average/odd/v0012.mrc", "data/average/even/v0012.mrc"}
    for half, array in (("odd", odd), ("even", even)):
        data = (tmp_path / f"data/average/{half}/v0012.mrc").read_bytes()
        assert np.array_equal(
            np.frombuffer(data, dtype="<f2", offset=1024).reshape(8, 8), array
        )
