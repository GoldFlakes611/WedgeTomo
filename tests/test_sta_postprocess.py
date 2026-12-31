"""Shell indexing, phase randomisation, map identity and native control."""

import mrcfile
import numpy as np
import pytest
from test_sta_average import average, direct, project, save
from test_sta_extraction import native, preview, submit
from test_sta_refine import registered

from wedgetomo import (
    relion_star,
    sta_assets,
    sta_average,
    sta_jobs,
    sta_native,
    sta_relion,
    storage,
)
from wedgetomo import sta_postprocess as post


def fsc(a, b):
    n = a.shape[0]
    z, y, x = np.indices((n, n, n // 2 + 1))
    radius = np.sqrt(np.minimum(z, n - z) ** 2 + np.minimum(y, n - y) ** 2 + x * x)
    shells = np.floor(radius + 0.5).astype(int)

    def totals(value):
        return np.bincount(shells.ravel(), weights=value.ravel())[: n // 2 + 1]

    u, v = np.fft.rfftn(a.astype(float)), np.fft.rfftn(b.astype(float))
    den = np.sqrt(totals(abs(u) ** 2) * totals(abs(v) ** 2))
    assert np.all(den > 0)
    corr = totals((u * v.conj()).real) / den
    if corr[0] <= 0:
        corr[0] = 1.0
    return corr, totals(np.ones_like(x))


def scramble(rng, volume):
    noise = np.fft.fftn(rng.normal(size=volume.shape))
    return np.fft.ifftn(abs(np.fft.fftn(volume)) * noise / abs(noise)).real


def options(**keys):
    return post.Postprocess(
        options=dict(
            random_seed=741,
            randomize_at_A=24.0,
            adhoc_bfac=-40.0,
            low_pass=12.0,
            force_mask=True,
            half_maps=True,
        ),
        **keys,
    )


def locate(asset, root):
    return asset.file.locate(root, asset.name, verify=True)


def mask_map(root, source, frame):
    z, y, x = np.mgrid[-16:16, -16:16, -16:16]
    mask = np.clip((14 - np.sqrt((x - 1) ** 2 + y * y + z * z)) / 4, 0, 1).astype(
        np.float32
    )
    path = source / "mask.mrc"
    save(path, mask)
    registration = sta_assets.Registration(
        role="soft-mask",
        frame=frame,
        hand="positive",
        origin="centered",
        source="radial taper",
        evidence="Coordinates relative to 16 in each dimension.",
    )
    spec = sta_assets.Import(
        path=str(path),
        sha256=storage.digest(path),
        registration=registration,
        retain=True,
    )
    return mask, submit(root, sta_jobs.request("map-import", "A", {}, spec))


@native
@pytest.mark.integration
def test_postprocess_and_matched_native_fsc(tmp_path):
    source, root, origin = project(tmp_path)
    recon = submit(root, average(origin))
    a, b = sta_average.pair(sta_relion.load(root, recon).maps)
    mask, mask_id = mask_map(root, source, a.registration.frame)
    names = dict(half1=a.name, half2=b.name)
    pins = dict(halves=recon, mask=mask_id)
    req = sta_jobs.request("relion-postprocess", "A", pins, options(names=names))
    plan = preview(root, req)
    assert plan["assets"]["mask"]["revision"] == mask_id
    assert plan["assets"]["half1"]["sha256"] == a.file.sha256
    assert plan["assets"]["half2"]["sha256"] == b.file.sha256
    result = submit(root, req)
    job = sta_relion.load(root, result)
    assert len(job.maps) == 6 and len(job.curves) == 4
    assert all(asset.grid().angpix == 4 for asset in job.maps.values())
    paths = [locate(item, root) for item in (a, b)]
    u, v = [mrcfile.read(path) for path in paths]
    raw, count = fsc(u, v)
    masked, _ = fsc(u * mask, v * mask)
    metrics = job.provenance["report"]
    cols = {k: np.array(v) for k, v in metrics["columns"].items()}
    assert np.array_equal(metrics["frequencies_per_A"], np.arange(17) / 128)
    assert all(
        (curve.half1, curve.half2) == (a.file.sha256, b.file.sha256)
        for curve in job.curves
    )
    assert [curve.mask for curve in job.curves] == [None] + [
        storage.digest(source / "mask.mrc")
    ] * 3
    corrected = masked.copy()
    r = cols[post.RANDOM][7:]
    corrected[7:] = (masked[7:] - r) / (1 - r)
    for label, expect in [
        (post.RAW, raw),
        (post.MASKED, masked),
        (post.FINAL, corrected),
    ]:
        error = np.max(abs(expect - cols[label]))
        print(label, "max error", float(error))
        assert error <= 1e-4
    rng = np.random.default_rng(77103)
    independent, _ = fsc(scramble(rng, u), scramble(rng, v))
    residual = abs(np.mean(independent[count >= 100]))
    print("scrambled absolute mean", float(residual))
    assert residual < 0.1
    crossing = next((i for i, c in enumerate(corrected) if c < 0.143), len(corrected))
    print("native FSC", metrics["resolution_A"], "first rejected shell", crossing)
    if 1 < crossing < len(corrected):
        assert abs(metrics["resolution_A"] - 128 / (crossing - 1)) < 0.001
    else:
        assert metrics["resolution_A"] is None
    (source / "Post").mkdir()
    tools = sta_native.relion(sta_native.command("postprocess"), delegates=("gs",))
    direct(
        source,
        "postprocess",
        "--i",
        str(paths[0]),
        "--i2",
        str(paths[1]),
        "--angpix",
        "4",
        "--mask",
        "mask.mrc",
        "--random_seed",
        "741",
        "--randomize_at_A",
        "24",
        "--adhoc_bfac",
        "-40",
        "--low_pass",
        "12",
        "--force_mask",
        "--half_maps",
        "--o",
        "Post/direct",
        environ=tools.env,
    )
    ctrl = relion_star.read(source / "Post/direct.star")
    for label, values in cols.items():
        direct_values = np.array([float(row[label]) for row in ctrl["fsc"]])
        assert np.max(abs(direct_values - values)) <= 1e-5
    assert (
        abs(
            float(ctrl["general"][0]["FinalResolution"])
            - float(metrics["general"]["FinalResolution"])
        )
        < 0.001
    )
    report = job.tree.need(job.provenance["fsc"], "fsc")
    assert report.revision == result
    with pytest.raises(ValueError, match="swapped"):
        post.inputs(root, pins, options(names=dict(half1=b.name, half2=a.name)))
    with pytest.raises(ValueError, match="two half"):
        post.inputs(root, {"half1": recon}, post.Postprocess())
    # With this pair the unmasked DC is negative. RELION cuts off FSC
    # weighting there. Use explicit low-pass filtering for this control.
    mtf = source / "transfer.star"
    mtf.write_text(
        "data_\n\nloop_\n_rlnResolutionInversePixel #1\n_rlnMtfValue #2\n0 1\n0.25 0.8\n0.5 0.4\n"
    )
    without_mask = sta_jobs.request(
        "relion-postprocess",
        "A",
        dict(halves=recon),
        post.Postprocess(
            options=dict(low_pass=12.0, skip_fsc_weighting=True, mtf_angpix=2.0),
            mtf=post.Transfer(path=str(mtf), sha256=storage.digest(mtf)),
        ),
    )
    plain = sta_relion.load(root, submit(root, without_mask))
    assert len(plain.maps) == len(plain.curves) == 1
    assert plain.curves[0].fsc[0] <= 0.0
    assert plain.curves[0].resolution_A is None
    assert np.max(abs(np.array(plain.curves[0].fsc)[1:] - raw[1:])) < 1e-4
    assert plain.provenance["settings"]["mtf_angpix"] == 2.0
    mtf.write_text(mtf.read_text().replace("0.25", "0.5"))
    with pytest.raises(ValueError, match="increasing"):
        post.check_transfer(mtf)


def test_postprocess_pair_mismatch(tmp_path):
    folder, root, _ = project(tmp_path)
    rng = np.random.default_rng(4231)

    def half(label, *, pitch=4, shift=0, swap=False, group="valid", sym="C6"):
        name = folder / f"h{label}-{pitch}-{shift}-{swap}-{group}-{sym}.mrc"
        save(name, rng.normal(size=(32, 32, 32)), pitch)
        with mrcfile.open(name, mode="r+") as m:
            m.header.origin.x = shift
            if swap:
                m.header.mapc, m.header.mapr = 2, 1
        return registered(
            root, name, "half", half=label, half_group=group, applied_symmetry=sym
        )

    h1 = half(1)
    spec = post.Postprocess()
    for variant, match in [
        (dict(pitch=3), "sampling|grid|pixel"),
        (dict(shift=4), "shifted"),
        (dict(swap=True), "axes|axis"),
        (dict(group="other"), "unrelated"),
        (dict(sym="D6"), "symmetry"),
    ]:
        with pytest.raises(ValueError, match=match):
            post.inputs(root, dict(half1=h1, half2=half(2, **variant)), spec)
    with pytest.raises(ValueError, match="threshold"):
        post.Postprocess(options=dict(randomize_at_A=8.0, randomize_at_fsc=0.4))

    h2 = half(2)
    pair = dict(half1=h1, half2=h2)
    mask = folder / "shifted-mask.mrc"
    save(mask, rng.integers(2, size=(32, 32, 32)))
    with mrcfile.open(mask, mode="r+") as m:
        m.header.origin.x = 4
    shifted = registered(root, mask, "mask")
    with pytest.raises(ValueError, match="shifted"):
        post.inputs(root, dict(pair, mask=shifted), spec)

    path = locate(post.inputs(root, pair, spec)["half2"], root)
    removed = path.rename(tmp_path / "disconnected.mrc")
    try:
        with pytest.raises(ValueError, match="missing.*restore"):
            post.inputs(root, pair, spec)
    finally:
        removed.rename(path)
    assert locate(post.inputs(root, pair, spec)["half2"], root) == path
