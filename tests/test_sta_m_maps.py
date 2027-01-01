"""Carry a registered half pair and binary mask across M and RELION."""

from types import SimpleNamespace

import mrcfile
import numpy as np
import pytest
from test_sta_assets import density, register

from wedgetomo import (
    science,
    sta_assets,
    sta_files,
    sta_m_species,
    sta_m_tables,
    sta_refine,
    storage,
)

FIT = "a" * 32
MASK = "b" * 32


def maps(tmp_path):
    def asset(name, data, role, *, half=None, history=()):
        path = tmp_path / name
        with mrcfile.new(path) as f:
            f.set_data(np.asarray(data, dtype="f4"))
            f.voxel_size = 2.0
        reg = register(
            role=role,
            applied_symmetry="C1",
            half=half,
            half_group=FIT if half else None,
        )
        ref = sta_files.File(
            revision=MASK if history else FIT,
            kind=role,
            role=name,
            sha256=storage.digest(path),
            size=path.stat().st_size,
        )
        return sta_assets.describe(
            ref.revision,
            name,
            sta_files.Tree(files={name: ref}),
            reg,
            sta_assets.inspect(path, reg),
            "fixture",
            history,
        )

    raw = density(tmp_path / "signal.mrc")
    noise = np.random.default_rng(215)
    a, b = (raw + noise.normal(0, 0.015, size=raw.shape) for _ in range(2))
    h1 = asset("run_half1_class001_unfil.mrc", a, "half", half=1)
    h2 = asset("run_half2_class001_unfil.mrc", b, "half", half=2)
    joint = (a + b) * 0.5
    ref = asset("run_class001.mrc", joint, "reference")
    transform = sta_assets.Transform(
        revision=MASK,
        parent=FIT,
        source_sha256=ref.file.sha256,
        tool="threshold",
        settings={"threshold": 0.08},
        reason="enclose all peaks",
        requested_symmetry=None,
        sampling_A=2.0,
        shape_xyz=(48,) * 3,
        command=science.Command(program="threshold", arguments=("0.08",)),
        build=science.Build(name="threshold", version="1", sha256=None),
    )
    mask = asset("mask.mrc", joint >= 0.08, "mask", history=(transform,))
    fit = SimpleNamespace(
        maps={m.name: m for m in (ref, h2, h1)},
        provenance=dict(half_maps="unfiltered", pose_symmetry="C1"),
    )
    return fit, h1, h2, ref, mask


def test_m_mask_and_pair_registration(tmp_path):
    fit, h1, h2, ref, mask = maps(tmp_path)
    assert sta_m_species.references(FIT, fit, mask, "C1") == (h1, h2)
    with pytest.raises(ValueError, match="symmetry"):
        sta_m_species.references(FIT, fit, mask, "O")
    with pytest.raises(ValueError, match="labelled"):
        sta_m_species.references("c" * 32, fit, mask, "C1")
    for bad in (
        mask.model_copy(update=dict(transforms=())),
        mask.model_copy(
            update=dict(
                transforms=(
                    mask.transforms[0].model_copy(
                        update=dict(source_sha256=h2.file.sha256)
                    ),
                )
            )
        ),
        mask.model_copy(
            update=dict(
                registration=mask.registration.model_copy(update=dict(frame="other"))
            )
        ),
        mask.model_copy(
            update=dict(
                header=mask.header.model_copy(update=dict(origin_A=(1.0, 0.0, 0.0)))
            )
        ),
        mask.model_copy(
            update=dict(volume=mask.volume.model_copy(update=dict(voxel_A=(4.0,) * 3)))
        ),
    ):
        with pytest.raises(ValueError):
            sta_m_species.references(FIT, fit, bad, "C1")
    for first in (
        h1.model_copy(
            update=dict(name=h2.name, tree=sta_files.Tree(files={h2.name: h1.file}))
        ),
        h1.model_copy(update=dict(registration=h2.registration)),
        h1.model_copy(
            update=dict(header=h1.header.model_copy(update=dict(axes_crs=(2, 1, 3))))
        ),
        h1.model_copy(update=dict(tree=sta_files.Tree(files={h1.name: h2.file}))),
    ):
        fit.maps[h1.name] = first
        with pytest.raises(ValueError):
            sta_m_species.references(FIT, fit, mask, "C1")
    del fit.maps[h1.name]
    with pytest.raises(ValueError):
        sta_m_species.references(FIT, fit, mask, "C1")


def test_two_named_assets_from_one_m_revision(tmp_path, monkeypatch):
    fit, h1, h2, ref, mask = maps(tmp_path)
    old = mask.model_copy(update=dict(revision=FIT))

    def load(root, revision, name):
        return {(FIT, ref.name): ref, (FIT, mask.name): old, (MASK, mask.name): mask}[
            revision, name
        ]

    monkeypatch.setattr(sta_assets, "load", load)
    monkeypatch.setattr(
        sta_files.Tree,
        "inputs",
        lambda self, root, names: {k: tmp_path / k for k in names},
    )
    spec = SimpleNamespace(
        names={"reference": ref.name, "mask": mask.name},
        mode="refine",
        options={},
        symmetry="C1",
    )
    batch = SimpleNamespace(
        grid=ref.grid(), selected=SimpleNamespace(population="complex A")
    )
    pins = dict(data="d" * 32, reference=FIT)
    assert sta_refine.inputs(tmp_path, pins, spec, batch) == dict(
        reference=ref, mask=old
    )
    assert sta_refine.inputs(tmp_path, pins | dict(mask=MASK), spec, batch) == dict(
        reference=ref, mask=mask
    )
    assert pins == dict(data="d" * 32, reference=FIT)
    spec.names["mask"] = h1.name
    monkeypatch.setattr(sta_assets, "load", lambda root, revision, name: fit.maps[name])
    with pytest.raises(ValueError, match="supply a mask"):
        sta_refine.inputs(tmp_path, pins, spec, batch)


def test_native_fsc_grid_and_provenance(tmp_path):
    fit, h1, h2, _, mask = maps(tmp_path)
    path = tmp_path / "apo_fsc.star"
    curves = fit.maps | {mask.name: mask}
    header = "data_\nloop_\n_wrpResolution #1\n_wrpFSCCorrected #2\n_wrpFSCUnmasked #3\n_wrpFSCMasked #4\n_wrpFSCRandomized #5\n"
    lines = [
        f"{96 / i if i else 'Infinity'} {1 - i / 24} 0.5 0.8 -0.1\n" for i in range(24)
    ]
    path.write_text(header + "".join(lines))
    corrected, unmasked, masked, random = sta_m_tables.curves(path, curves, 5.0)
    for item in [corrected, unmasked, masked, random]:
        assert (item.half1, item.half2) == (h1.file.sha256, h2.file.sha256)
        np.testing.assert_allclose(
            item.frequency_per_A, np.arange(24) / 96, rtol=0, atol=1e-14
        )
        assert item.mask == (None if item is unmasked else mask.file.sha256)
        assert item.resolution_A == (5.0 if item is corrected else None)
    assert (
        random.fsc == (-0.1,) * 24
        and masked.fsc == (0.8,) * 24
        and unmasked.fsc == (0.5,) * 24
    )
    for bad in [
        lines[:20],
        lines[::-1],
        [lines[0], lines[1].replace("96.0", "48.0"), *lines[2:]],
    ]:
        path.write_text(header + "".join(bad))
        with pytest.raises(ValueError):
            sta_m_tables.curves(path, curves, 5.0)
