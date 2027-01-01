"""An asymmetric density at (+12, -8, +4) Å and two weaker landmarks."""

import base64
import json
import os
import shutil
import subprocess

import mrcfile
import numpy as np
import pytest

from wedgetomo import sta_assets as maps
from wedgetomo import sta_files, sta_jobs, storage


def density(path, *, origin=0, axes=(1, 2, 3), pitch=2.0, mirror=False):
    z, y, x = np.indices((48, 48, 48))
    values = np.zeros_like(x, dtype="f4")
    for a, b, c, peak in [(30, 20, 26, 1), (21, 18, 16, 0.41), (12, 28, 28, 0.34)]:
        values += peak * np.exp(-((a - x) ** 2 + (b - y) ** 2 + (c - z) ** 2) / 7.9)
    if mirror:
        values = values[:, :, ::-1].copy()
    with mrcfile.new(path) as f:
        f.set_data(values)
        f.voxel_size = pitch
        f.header.origin.x = origin
        f.header.mapc, f.header.mapr, f.header.maps = axes
    return values


def register(**change):
    return maps.Registration(
        **{
            "role": "reference",
            "frame": "complex A",
            "source": "asymmetric control",
            "origin": "centered",
            "hand": "positive",
            "evidence": "simulated reference",
            **change,
        }
    )


def header(tmp_path, **kwargs):
    path = tmp_path / "model.mrc"
    a = density(path, **kwargs)
    reg = register()
    view = maps.inspect(path, reg)
    native = sta_files.File(
        revision="1" * 32,
        role="asset-1",
        kind="reference",
        sha256=storage.digest(path),
        size=path.stat().st_size,
    )
    item = maps.describe(
        native.revision,
        path.name,
        sta_files.Tree(files={path.name: native}),
        reg,
        view,
        "simple",
    )
    assert item.header.dimensions_xyz == (48, 48, 48)
    assert base64.b64decode(view.mrc_base64) == path.read_bytes()[:1024]
    assert (
        item.registration.declared_symmetry is None
        and item.registration.applied_symmetry is None
    )
    return a, item


@pytest.mark.parametrize(
    ("cfg", "error"),
    [
        ({"origin": 2.0}, "origin"),
        ({"axes": (2, 1, 3)}, "axes"),
        ({"pitch": (1.0, 2.0, 3.0)}, "anisotropic"),
    ],
)
def test_rich_headers_available_but_not_consumed(tmp_path, cfg, error):
    _, item = header(tmp_path, **cfg)
    with pytest.raises(ValueError, match=error):
        item.grid()


def test_grid_and_independent_landmarks(tmp_path):
    original, item = header(tmp_path)
    assert item.grid().angpix == 2.0
    assert item.volume.physical(30, 20, 26) == (12.0, -8.0, 4.0)
    mirror = density(tmp_path / "mirrored.mrc", mirror=True)
    assert np.argmax(mirror) != np.argmax(original)
    assert np.unravel_index(np.argmax(mirror), mirror.shape)[-1] == 17
    with pytest.raises(ValueError, match="conflicting supplied"):
        maps.inspect(tmp_path / "model.mrc", register(sampling_A=(3.0, 3.0, 3.0)))
    with pytest.raises(ValueError, match="conflicting declared"):
        register(declared_symmetry="O", applied_symmetry="D6")
    with pytest.raises(ValueError, match="half-map"):
        register(role="half", half=1)
    with pytest.raises(ValueError, match="mask"):
        maps.inspect(tmp_path / "model.mrc", register(role="mask"))


def import_map(root, path, retain):
    recipe = sta_jobs.request(
        "map-import",
        "map",
        {},
        maps.Import(
            path=str(path),
            registration=register(),
            sha256=storage.digest(path),
            retain=retain,
        ),
    )
    result = sta_jobs.submit(root, recipe)
    assert result["state"] == "succeeded", result["detail"]
    return result["revision"]


def test_sphere_reference(tmp_path):
    root = tmp_path / "project"
    storage.initialize(root, "spheres")

    def recipe(diameter):
        return sta_jobs.request(
            "map-sphere",
            "map",
            {},
            maps.Sphere(frame="apoferritin", box=64, pixel_A=4.0, diameter_A=diameter),
        )

    with pytest.raises(ValueError, match="clipped"):
        recipe(258.0)
    job = recipe(130.0)
    assert (
        sta_jobs.preview(root, job)["product"]["metadata"]["preview"]["radius_px"]
        == 16.25
    )
    reply = sta_jobs.submit(root, job)
    assert reply["state"] == "succeeded", reply["detail"]
    sphere = maps.load(root, reply["revision"])
    assert sphere.grid("O").angpix == 4 and sphere.registration.applied_symmetry is None
    data = mrcfile.read(sphere.file.locate(root, sphere.name, verify=True))
    z, y, x = np.ogrid[-128:128:4, -128:128:4, -128:128:4]
    assert np.array_equal(data, (x * x + y * y + z * z) <= 65**2)


def test_offline_external_map_and_retained_copy(tmp_path):
    p = tmp_path / "project"
    storage.initialize(p, "assets")
    path = tmp_path / "input.mrc"
    density(path)
    ext = import_map(p, path, False)
    copy = import_map(p, path, True)
    moved = tmp_path / "relocated"
    shutil.move(p, moved)
    path.unlink()
    asset = maps.load(moved, ext)
    assert asset.file.external and asset.volume.voxel_A == (2.0, 2.0, 2.0)
    with pytest.raises(ValueError, match="relink"):
        asset.file.locate(moved, asset.name, verify=True)
    kept = maps.load(moved, copy)
    assert kept.file.sha256 == asset.file.sha256
    dest = tmp_path / "export"
    sta_files.export(moved, copy, dest)
    assert storage.digest(dest / kept.name) == asset.file.sha256
    assert not kept.file.external


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1", reason="pinned native utilities"
)
def test_native_preparation_and_immutable_register(tmp_path):
    root = tmp_path / "p"
    storage.initialize(root, "maps")
    path = tmp_path / "input.mrc"
    original = density(path)
    first = import_map(root, path, False)
    registered = maps.load(root, first)

    def derive(tool, options, base=first):
        edit = maps.Prepare(tool=tool, values=options, reason="test native preparation")
        recipe = sta_jobs.request("map-prepare", "map", {"map": base}, edit)
        config = tmp_path / "options.json"
        config.write_text(recipe.model_dump_json())
        preview = json.loads(
            subprocess.check_output(["wedge", "sta", "preview", root, config])
        )
        assert preview == sta_jobs.preview(root, recipe)
        reply = sta_jobs.submit(root, recipe)
        assert reply["state"] == "succeeded", reply["detail"]
        item = maps.load(root, reply["revision"])
        assert item.transforms[-1].parent == base
        assert item.transforms[-1].build.name == "relion_" + tool
        with mrcfile.open(item.file.locate(root, item.name, verify=True)) as f:
            volume = f.data.copy()
        return item, volume

    for key, value, n, peak, pitch in [
        ("new_box", 40, 40, (26, 16, 22), 2),
        ("rescale_angpix", 4, 24, (15, 10, 13), 4),
        ("lowpass", 10, 48, (30, 20, 26), 2),
        ("force_header_angpix", 4, 48, (30, 20, 26), 4),
    ]:
        item, data = derive("image_handler", {key: value})
        assert data.shape == (n, n, n)
        assert tuple(np.unravel_index(data.argmax(), data.shape)[::-1]) == peak
        assert item.grid().angpix == pytest.approx(pitch, abs=1e-5)
        if key == "force_header_angpix":
            np.testing.assert_array_equal(data, original)
            with pytest.raises(ValueError, match="sampling"):
                maps.compatible(registered, item)
        elif key == "lowpass":
            assert data.max() < original.max()
    mask, binary = derive("mask_create", {"ini_threshold": 0.5})
    np.testing.assert_array_equal(binary, original > 0.5)
    assert np.count_nonzero(binary) == 57
    assert mask.registration.role == "mask"
    z, y, x = np.indices(original.shape)
    radius = np.sqrt((x - 30) ** 2 + (y - 20) ** 2 + (z - 26) ** 2)
    for width in (0.0, 4.0):
        item, pixels = derive(
            "mask_create",
            dict(
                denovo=True,
                center_x=6.0,
                center_y=-4.0,
                center_z=2.0,
                outer_radius=9.0,
                width_soft_edge=width,
            ),
        )
        options = item.transforms[-1].settings
        assert "i" not in options and options["box_size"] == 48
        assert item.registration.applied_symmetry is None
        assert item.registration.frame == registered.registration.frame
        if width:
            target = 0.5 * (1 + np.cos(np.pi * np.clip((radius - 9) / width, 0, 1)))
            print("off-centre cosine taper maximum error", np.max(abs(pixels - target)))
            np.testing.assert_allclose(pixels, target, rtol=0, atol=1e-5)
        else:
            np.testing.assert_array_equal(pixels, radius < 9)
    soft, data = derive(
        "mask_create",
        {"ini_threshold": 0.5, "extend_inimask": 2.0, "width_soft_edge": 3.0},
    )
    assert soft.registration.role == "soft-mask" and data.min() == 0 and data.max() == 1
    assert np.count_nonzero(data) == 1039 and (data[binary == 1] == 1).all()
    maps.compatible(registered, soft)
    child, _ = derive("image_handler", {"new_box": 40}, base=mask.revision)
    assert len(child.transforms) == 2
    assert child.transforms[0].settings["ini_threshold"] == 0.5
    assert maps.load(
        root, first
    ) == registered and registered.file.sha256 == storage.digest(path)
    with storage.transaction(root, reading=True) as db:
        assert not db.execute(
            "SELECT role FROM artifacts WHERE revision=? AND role!='record.json'",
            (first,),
        ).fetchall()
