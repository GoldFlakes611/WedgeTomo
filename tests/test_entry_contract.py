"""Independent rehashed snapshot controls for ordered intake and cross-project transfer."""

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from entry_fixtures import document, write
from test_intake import publish

from wedgetomo import (
    entry_contract,
    intake,
    metadata,
    profiles,
    requests,
    science,
    services,
    snapshot,
    storage,
    transfer,
)


def _copy(project: Path, rid: str, folder: Path) -> Path:
    with storage.transaction(project, reading=True) as db:
        row = storage.one(db, "SELECT path FROM publications WHERE revision=?", rid)
        target = folder / (rid + ".wtmd")
        shutil.copyfile(project / row[0], target)
    return target


def _rewrite(file, mutate, *, new_receipt=False, change_outputs=None):
    """Change the scientific statement while repairing both SQLite document digests."""

    def text(doc):
        return json.dumps(
            doc,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def checksum(doc):
        return hashlib.sha256(text(doc).encode()).hexdigest()

    with closing(sqlite3.connect(file)) as db:
        member = json.loads(db.execute("SELECT document FROM member").fetchone()[0])
        header = json.loads(db.execute("SELECT document FROM header").fetchone()[0])
        engine = header["provenance"]["execution"]
        mutate(member, engine)
        if change_outputs:
            change_outputs(header["provenance"]["outputs"])
        if new_receipt:
            # A matching semantic receipt still cannot override the original intake.json.
            changed = science.Member.model_validate_json(text(member))
            engine["effective"][-1]["value"] = [entry_contract._token(changed)]
        header["members"][0]["sha256"] = checksum(member)
        db.execute("UPDATE member SET document=?", (text(member),))
        db.execute(
            "UPDATE header SET document=?,sha256=?", (text(header), checksum(header))
        )
        db.commit()


def _reject(dest, path, source, *, portable=True):
    if portable:
        with pytest.raises(ValueError):
            snapshot.read(path)
    else:
        snapshot.read(path)
    with pytest.raises(ValueError):
        transfer.ingest(dest, path, assets=source, expected=storage.digest(path))
    with storage.transaction(dest, reading=True) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def _except_roles(source, path, folder, *roles):
    data = snapshot.read(path)
    files = data.members["setB"].resources()
    missing = {files[n].path for n in roles}
    for name in data.locations():
        if name not in missing:
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
    return folder


@pytest.mark.parametrize(
    "kind", ["movies", "views", "unaligned", "fitted", "resampled", "volume", "linked"]
)
def test_verified_entry_transfer_and_inert_copy(project, tmp_path, kind):
    base = tmp_path / "source"
    doc = document(
        base, "volume" if kind == "linked" else kind, linked=kind == "linked"
    )
    rev = publish(project, write(base, doc))
    path = _copy(project, rev, tmp_path)
    original = snapshot.read(path)
    partial = _except_roles(project, path, tmp_path / "survivors", "intake.json")
    for folder, assets in [("bound", project), ("inert", None), ("partial", partial)]:
        target = tmp_path / folder
        storage.initialize(target, "Receiver")
        result = transfer.ingest(
            target, path, assets=assets, expected=storage.digest(path)
        )
        assert result["state"] == "succeeded"
        with storage.transaction(target, reading=True) as db:
            received = metadata.load(db, result["revision"]).members["setB"]
        m = original.members["setB"]
        assert received.views == m.views and received.density == m.density
        assert all(
            a.locator
            == (
                "portable"
                if assets and not (folder == "partial" and a.role == "intake.json")
                else "unresolved"
            )
            for a in received.assets
        )
        assert [a.sha256 for a in received.assets] == [a.sha256 for a in m.assets]


@pytest.mark.parametrize(
    ("kind", "mutate", "new_receipt"),
    [
        (
            "movies",
            lambda m, e: m["views"][0]["frames"].update(count=6, dose_e_A2=[0.25] * 6),
            False,
        ),
        ("movies", lambda m, e: m["gain"].update(flip_y=not m["gain"]["flip_y"]), True),
        ("views", lambda m, e: m["views"][0].update(acquisition=100), False),
        ("unaligned", lambda m, e: m["stack_ids"].reverse(), False),
        (
            "fitted",
            lambda m, e: m["views"][0]["transform"]["rigid"].update(
                shift_px=[15.0, 0.0]
            ),
            False,
        ),
        (
            "fitted",
            lambda m, e: m["views"][0]["transform"]["rigid"].update(
                shift_px=[15.0, 0.0]
            ),
            True,
        ),
        (
            "fitted",
            lambda m, e: m["views"][2].update(transform=None, transform_state="absent"),
            False,
        ),
        ("fitted", lambda m, e: e["effective"][0].update(value="resampled"), False),
        ("fitted", lambda m, e: m.update(history=[]), False),
        ("volume", lambda m, e: m["volume"]["parents"].append("3" * 64), False),
        (
            "linked",
            lambda m, e: (
                m["density"]["grid"].update(angpix=9.0),
                m["volume"].update(voxel_A=[9.0] * 3),
            ),
            False,
        ),
        ("resampled", lambda m, e: m["aligned_ids"].reverse(), False),
    ],
)
def test_contradictory_entry_snapshot(project, tmp_path, kind, mutate, new_receipt):
    base = tmp_path / "source"
    doc = document(
        base, "volume" if kind == "linked" else kind, linked=kind == "linked"
    )
    rev = publish(project, write(base, doc))
    path = _copy(project, rev, tmp_path)
    dest = tmp_path / "target"
    storage.initialize(dest, "Cross")
    _rewrite(path, mutate, new_receipt=new_receipt)
    _reject(dest, path, project, portable=not new_receipt)


def test_applied_ledger_order_survives_relocation_and_transfer(project, tmp_path):
    base = tmp_path / "source"
    rev = publish(project, write(base, document(base, "fitted")))
    key = "wedge.resample"
    query = requests.Request(
        format="wedge.science-request/1",
        profile=key,
        inputs=[requests.Target(series="setB", pins={profiles.get(key).role: rev})],
    )
    result = services.execute(
        project, query, expected=services.preview(project, query).receipt
    )
    path = _copy(project, result.tasks[0].revision, tmp_path)
    received = tmp_path / "received"
    storage.initialize(received, "Relocated")
    assert transfer.ingest(received, path, assets=project)["state"] == "succeeded"
    dest = tmp_path / "target"
    storage.initialize(dest, "Cross")
    _rewrite(path, lambda m, e: m["aligned_ids"].reverse(), new_receipt=True)
    _reject(dest, path, project)


def test_portable_eer_header_and_histograms(project, tmp_path):
    from test_detector_io import codecs, eer_file

    codecs()
    doc = eer_file(tmp_path / "detector.eer")
    rev = publish(project, write(tmp_path, doc))
    dest = tmp_path / "target"
    storage.initialize(dest, "Reader")
    for name in ("histogram", "nominal", "allocation"):
        path = _copy(project, rev, tmp_path)

        def mutate(m, execution, name=name):
            readout = m["acquisition"]["readout"]
            if name == "histogram":
                readout["groups"][0]["sha256"] = "c" * 64
            elif name == "nominal":
                readout["nominal_e_A2"] = 555.0
            else:
                readout["allocation"] = "none"
                for group in readout["groups"]:
                    group["allocated_e_A2"] = None

        _rewrite(path, mutate, new_receipt=name == "histogram")
        _reject(dest, path, project, portable=name != "histogram")


@pytest.mark.parametrize("scope", ["member", "outputs", "aggregate"])
def test_reversed_derived_projection_binding(project, tmp_path, scope):
    import mrcfile
    from test_image_steps import request, start

    original = start(project, tmp_path, "fitted", rotate=True)
    q = request(original, "wedge.resample")
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    rid = result.publication if scope == "aggregate" else result.tasks[0].revision
    path = _copy(project, rid, tmp_path)
    data = snapshot.read(path)
    resource = data.members["setB"].resources()["aligned.mrc"]
    control = tmp_path / "control"
    storage.initialize(control, "Clean")
    assert (
        transfer.ingest(control, path, assets=project, expected=storage.digest(path))[
            "state"
        ]
        == "succeeded"
    )
    dest = tmp_path / "receiver"
    storage.initialize(dest, "Modified")
    alt = project / "reverse.mrc"
    shutil.copyfile(project / resource.path, alt)
    with mrcfile.mmap(alt, mode="r+") as f:
        f.data[:] = f.data[::-1].copy()
    assert storage.digest(alt) != resource.sha256

    def redirect(items):
        a = next(x for x in items if x["role"] == "aligned.mrc")
        a.update(path=alt.name, sha256=storage.digest(alt))

    _rewrite(
        path,
        lambda m, e: redirect(m["assets"]),
        new_receipt=True,
        change_outputs=redirect if scope == "outputs" else None,
    )
    _reject(dest, path, project, portable=scope == "member")


@pytest.mark.parametrize(
    "source,op,key,value",
    [
        ("movies", "wedge.integrate", "binning", 4),
        ("movies", "wedge.integrate", "gain", "none"),
        ("views", "wedge.stack", "order", "reversed"),
        ("fitted", "wedge.resample", "boundary", "wrap"),
    ],
)
def test_derived_settings_must_match_products(
    project, tmp_path, source, op, key, value
):
    from test_image_steps import request, start

    original = start(project, tmp_path, source)
    q = request(original, op)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    path = _copy(project, result.tasks[0].revision, tmp_path)

    def change(m, e):
        next(x for x in e["effective"] if x["name"] == key).update(value=value)

    _rewrite(path, change)
    dest = tmp_path / "receiver"
    storage.initialize(dest, "Modified")
    _reject(dest, path, project)


@pytest.mark.parametrize("anisotropic", [False, True])
def test_decimal_cell_length_conflicts_still_fail(project, tmp_path, anisotropic):
    import entry_fixtures
    import mrcfile

    base = tmp_path / "map"
    doc = document(base, "volume")
    path = base / "volume.mrc"
    with mrcfile.mmap(path, mode="r+") as f:
        good = entry_fixtures.PITCH
        bad = good * 1.00001
        f.voxel_size = (good, bad, good) if anisotropic else bad
    doc["source"]["file"] = entry_fixtures.asset(path)
    with pytest.raises(ValueError, match="sampling"):
        intake.preview(project, write(base, doc))


@pytest.mark.parametrize("tiff", [False, True])
def test_derived_job_record_binds_order_and_exact_corrections(project, tmp_path, tiff):
    from test_image_steps import request, start

    original = start(project, tmp_path, "movies", tiff=tiff)
    req = request(original, "wedge.integrate", binning=2)
    result = services.execute(
        project, req, expected=services.preview(project, req).receipt
    )
    assert result.state == "succeeded"
    altered = tmp_path / "altered"
    storage.initialize(altered, "Modified")
    accepted = tmp_path / "accepted"
    storage.initialize(accepted, "Original")

    def reverse_roles(m, _):
        a, b = m["views"][0], m["views"][-1]
        for key in ("image", "plane_sha256"):
            a[key], b[key] = b[key], a[key]

    def reverse_assets(m, _):
        first, last = m["views"][0], m["views"][-1]
        files = {a["role"]: a for a in m["assets"]}
        a, b = files[first["image"]], files[last["image"]]
        for key in ("path", "sha256"):
            a[key], b[key] = b[key], a[key]
        first["plane_sha256"], last["plane_sha256"] = (
            last["plane_sha256"],
            first["plane_sha256"],
        )

    def wrong_angle(m, _):
        m["views"][1]["effective_deg"] = -33.0

    def wrong_plane(m, _):
        m["views"][1]["plane_sha256"] = "4" * 64

    def wrong_history(m, _):
        m["history"].pop()

    for rid in (result.tasks[0].revision, result.publication):
        original_path = _copy(project, rid, tmp_path)
        rebound = transfer.ingest(
            accepted,
            original_path,
            assets=project,
            expected=storage.digest(original_path),
        )
        assert rebound["state"] == "succeeded"
        for mutate in (
            reverse_roles,
            reverse_assets,
            wrong_angle,
            wrong_plane,
            wrong_history,
        ):
            path = _copy(project, rid, tmp_path)
            _rewrite(path, mutate, new_receipt=True)
            with pytest.raises(ValueError):
                transfer.ingest(
                    altered, path, assets=project, expected=storage.digest(path)
                )
    with storage.transaction(altered, reading=True) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_gathered_record_disallows_unreported_change_of_interpolation(
    project, tmp_path
):
    from test_image_steps import request, start

    source = start(project, tmp_path, "fitted")
    req = request(source, "wedge.resample")
    result = services.execute(
        project, req, expected=services.preview(project, req).receipt
    )
    dest = tmp_path / "receiver"
    storage.initialize(dest, "Receiver")

    def change(m, _):
        event = next(
            t
            for t in m["history"]
            if t["operation"] == "alignment" and t["state"] == "applied"
        )
        next(v for v in event["settings"] if v["name"] == "kernel")["value"] = "nearest"

    for rid in (result.tasks[0].revision, result.publication):
        file = _copy(project, rid, tmp_path)
        _rewrite(file, change, new_receipt=True)
        # The direct operation contains enough information to reject the
        # altered kernel before reading assets. A set still uses the source.
        _reject(dest, file, project, portable=rid == result.tasks[0].revision)


@pytest.mark.parametrize(
    "kind,operation,historical,role",
    [
        ("views", "wedge.stack", "unaligned", "stack.mrc"),
        ("fitted", "wedge.resample", "resampled", "aligned.mrc"),
    ],
)
def test_individual_operation_preserves_its_actual_input_boundary(
    project, tmp_path, kind, operation, historical, role
):
    """Identical output samples cannot turn external preparation into a new operation."""
    import mrcfile
    from entry_fixtures import asset, sha
    from test_image_steps import load, request

    before, after = tmp_path / "source", tmp_path / "retained"
    spec = document(before, kind)
    rows = spec["source"]["views"]
    rows[2].update(exclusion=None, tilt_deg=18.0)
    start = publish(project, write(before, spec))
    q = request(start, operation)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    task = result.tasks[0].revision
    produced = load(project, task).resources()[role]
    old = document(after, historical)
    path = after / "external.mrc"
    shutil.copyfile(project / produced.path, path)
    with mrcfile.open(path) as f:
        old["source"].update(
            views=rows,
            xy=list(f.data.shape[1:][::-1]),
            file=asset(path),
            planes=[
                dict(view=v["id"], sha256=sha(p.tobytes()))
                for v, p in zip(rows, f.data, strict=True)
            ],
        )
    stored = publish(project, write(after, old))
    archived = load(project, stored)
    assert archived.resources()[role].sha256 == produced.sha256
    assert not services.preview(project, request(stored, operation)).eligible
    receiver = tmp_path / "legitimate"
    storage.initialize(receiver, "Control")
    for rid in (stored, task):
        assert (
            transfer.ingest(receiver, _copy(project, rid, tmp_path), assets=project)[
                "state"
            ]
            == "succeeded"
        )

    def substitute(row, engine, meta, assets, replace):
        row.update(archived.model_dump(mode="json"))
        for a in row["assets"]:
            if a["role"] == role:
                a["path"] = produced.path

    bad = _copy(project, task, tmp_path)
    _rebind(project, bad, substitute)
    target = tmp_path / "refusal"
    storage.initialize(target, "Reject")
    with pytest.raises(ValueError, match="stack does not match selected view order"):
        snapshot.read(bad)
    _reject(target, bad, project)


def test_eer_counts_are_committed_independently_of_the_snapshot(project, tmp_path):
    from test_detector_io import codecs, eer_file

    codecs()
    rev = publish(project, write(tmp_path, eer_file(tmp_path / "frames.eer")))
    dest = tmp_path / "altered"
    storage.initialize(dest, "Detector")

    def move_count(m, _):
        frames = m["acquisition"]["readout"]["frames"]
        frames[0]["events"] += 1
        frames[1]["events"] -= 1

    path = _copy(project, rev, tmp_path)
    _rewrite(path, move_count, new_receipt=True)
    _reject(dest, path, project, portable=False)
    for action in ("missing", "version", "digest"):

        def change(m, e, action=action):
            reader = next(row for row in e["builds"] if row["name"] == "imagecodecs")
            if action == "missing":
                e["builds"].remove(reader)
            elif action == "version":
                reader["version"] = "2020.1.1"
            else:
                reader["sha256"] = "5" * 64

        path = _copy(project, rev, tmp_path)
        _rewrite(path, change)
        _reject(dest, path, project)


def test_tiff_reader_version_is_part_of_the_qualified_profile(project, tmp_path):
    from test_image_steps import request, start

    rev = start(project, tmp_path, "movies", tiff=True)
    req = request(rev, "wedge.integrate", binning=2)
    result = services.execute(
        project, req, expected=services.preview(project, req).receipt
    )
    assert result.state == "succeeded"
    dest = tmp_path / "altered"
    storage.initialize(dest, "Detector")
    for rid in (rev, result.tasks[0].revision):
        for tool in ("imagecodecs", "tifffile"):

            def change(m, e, tool=tool):
                next(row for row in e["builds"] if row["name"] == tool)["version"] = (
                    "2020.1.1"
                )

            path = _copy(project, rid, tmp_path)
            _rewrite(path, change)
            _reject(dest, path, project)


@pytest.mark.parametrize("tiff", [False, True])
def test_unknown_producer_version_cannot_disable_bound_record(project, tmp_path, tiff):
    from test_image_steps import request, start

    source = start(project, tmp_path, "movies", tiff=tiff)
    q = request(source, "wedge.integrate", binning=2)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    bad = tmp_path / "foreign"
    storage.initialize(bad, "Other")
    for rid in (source, result.tasks[0].revision, result.publication):
        for version in ("wedge.science/2", "incompatible/1", "wedge.intake/9"):
            path = _copy(project, rid, tmp_path)
            _rewrite(
                path,
                lambda m, e, version=version: e.update(adapter=version),
                new_receipt=True,
            )
            _reject(bad, path, project)
    for operation in ("wedge.results", "unknown.aggregation"):

        def swap(m, execution, operation=operation):
            execution.update(adapter="wedge.science/2", operation=operation)
            first, last = m["views"][0], m["views"][-1]
            assets = {a["role"]: a for a in m["assets"]}
            a, b = assets[first["image"]], assets[last["image"]]
            for field in ("path", "sha256"):
                a[field], b[field] = b[field], a[field]
            first["plane_sha256"], last["plane_sha256"] = (
                last["plane_sha256"],
                first["plane_sha256"],
            )

        path = _copy(project, result.publication, tmp_path)
        _rewrite(path, swap, new_receipt=True)
        _reject(bad, path, project)


@pytest.mark.parametrize("tiff", [False, True])
def test_contradictory_producer_record_blocks_asset_transfer(project, tmp_path, tiff):
    from test_image_steps import request, start

    source = start(project, tmp_path, "movies", tiff=tiff)
    q = request(source, "wedge.integrate", binning=2)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    good, bad = tmp_path / "good", tmp_path / "bad"
    for target in good, bad:
        storage.initialize(target, "Receiver")
    for rid, mutations in (
        (
            source,
            [
                lambda d: d["metadata"]["readers"][-1].update(version="2020.11.11"),
                lambda d: d["metadata"]["ordered_ids"].reverse(),
                lambda d: d["metadata"]["inputs"].update({"gain.mrc": "7" * 64}),
            ],
        ),
        (
            result.tasks[0].revision,
            [
                lambda d: d["metadata"]["checks"].update(VALIDATE_PRODUCTS="failed"),
                lambda d: d["metadata"].update(products=[]),
                lambda d: d["metadata"].update(receipt="unrecorded"),
            ],
        ),
        (
            result.publication,
            [
                lambda d: d["metadata"]["choices"][0].update(revision="2" * 32),
                lambda d: d["metadata"]["choices"][0].update(reason="alternative"),
                lambda d: d["metadata"].update(purpose="selection"),
            ],
        ),
    ):
        doc = _copy(project, rid, tmp_path)
        provenance = snapshot.read(doc).header.provenance
        assert (
            transfer.ingest(good, doc, assets=project, expected=storage.digest(doc))[
                "state"
            ]
            == "succeeded"
        )
        ref = next(a for a in provenance.outputs if a.role == "record.json")
        for mutate in (
            *mutations,
            lambda d: d.pop("metadata"),
            lambda d: d.update(kind="other"),
            lambda d: d.update(format="wedge.catalog/2"),
        ):
            original = json.loads((project / ref.path).read_bytes())
            mutate(original)
            changed = project / "conflicting.json"
            changed.write_text(json.dumps(original))
            token = storage.digest(changed)

            def redirect(outputs, changed=changed, token=token):
                next(a for a in outputs if a["role"] == "record.json").update(
                    path=changed.name,
                    size=changed.stat().st_size,
                    sha256=token,
                )

            def reseal(m, e, token=token):
                next(t for t in e["effective"] if t["name"] == entry_contract.PRODUCT)[
                    "value"
                ] = token

            doc = _copy(project, rid, tmp_path)
            _rewrite(doc, lambda m, e: None, change_outputs=redirect)
            _reject(bad, doc, project)
            # Even replacing the record digest in the execution cannot make
            # an inconsistent product agree with its scientific evidence.
            _rewrite(doc, reseal)
            _reject(bad, doc, project, portable=False)


def _rebind(project, path, change):
    """Restamp the product record, execution and snapshot after changing an assertion."""
    from wedgetomo import entry_derived

    outputs = {}

    def mutate(row, engine):
        data = snapshot.read(path)
        outputs.update(
            (r.role, r.model_dump(mode="json")) for r in data.header.provenance.outputs
        )
        product = outputs["record.json"]
        record = json.loads((project / product["path"]).read_text())
        assets = {r["role"]: r for r in row["assets"]}

        def replace(role, content):
            file = project / ("other-" + role)
            file.write_bytes(content)
            for group in (assets, outputs):
                if role in group:
                    group[role].update(
                        path=file.name, size=len(content), sha256=storage.digest(file)
                    )

        change(row, engine, record["metadata"], assets, replace)
        member = science.Member.model_validate_json(json.dumps(row))
        record.update(
            entry_derived.bind(
                (member,), science.Execution.model_validate_json(json.dumps(engine))
            )
        )
        replace("record.json", storage.encode(record).encode())
        engine["effective"][-2]["value"] = product["sha256"]

    _rewrite(
        path,
        mutate,
        new_receipt=True,
        change_outputs=lambda group: group.__setitem__(
            slice(None), list(outputs.values())
        ),
    )


@pytest.mark.parametrize("tiff", [False, True])
def test_movie_roles_and_resealed_sums_still_need_raw_exposures(
    project, tmp_path, tiff
):
    from test_image_steps import request, start

    initial = start(project, tmp_path, "movies", tiff=tiff)
    q = request(initial, "wedge.integrate", binning=2)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    dest = tmp_path / "target"
    storage.initialize(dest, "Receiver")

    def alias(row, engine):
        row.update(
            json.loads(json.dumps(row).replace('"intake.json"', '"ledger.json"'))
        )
        del engine["effective"][-2:]

    def swap(row, engine, meta, assets, replace):
        a, b = row["views"][0], row["views"][-1]
        left, right = a["image"], b["image"]
        x, y = ((project / assets[role]["path"]).read_bytes() for role in (left, right))
        assert x != y
        replace(left, y)
        replace(right, x)
        a["plane_sha256"], b["plane_sha256"] = b["plane_sha256"], a["plane_sha256"]
        if "measurements" in meta:
            planes = meta["measurements"]["plane_sha256"]
            planes[left], planes[right] = planes[right], planes[left]

    for rid in (result.tasks[0].revision, result.publication):
        path = _copy(project, rid, tmp_path)
        _rewrite(path, alias)
        _reject(dest, path, project)
        path = _copy(project, rid, tmp_path)
        _rebind(project, path, swap)
        snapshot.read(path)
        with pytest.raises(ValueError, match="original movie and gain"):
            transfer.ingest(dest, path, assets=project, expected=storage.digest(path))
    with storage.transaction(dest, reading=True) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_duplicate_total_cannot_mask_changed_eer_counts_or_coordinates(
    project, tmp_path
):
    import numpy as np
    from test_detector_io import codecs, eer_file

    codecs()
    rev = publish(project, write(tmp_path, eer_file(tmp_path / "frames.eer")))
    dest = tmp_path / "receiver"
    storage.initialize(dest, "Receiver")

    def counts(row, engine, meta, assets, replace):
        frames = row["acquisition"]["readout"]["frames"]
        frames[0]["events"] += 1
        frames[1]["events"] -= 1

    def moved(row, engine, meta, assets, replace):
        role = "counts.mrc"
        blob = bytearray((project / assets[role]["path"]).read_bytes())
        pixels = np.frombuffer(blob, dtype="<u2", count=4096**2, offset=1024)
        assert (pixels[1], pixels[2]) == (1, 0)
        pixels[1:3] = (0, 1)
        row["acquisition"]["readout"]["groups"][0]["sha256"] = hashlib.sha256(
            pixels
        ).hexdigest()
        replace(role, blob)

    for case, message in (
        (counts, "header or frames"),
        (moved, "original detector events"),
    ):
        path = _copy(project, rev, tmp_path)
        _rebind(project, path, case)
        snapshot.read(path)
        with pytest.raises(ValueError, match=message):
            transfer.ingest(dest, path, assets=project, expected=storage.digest(path))


def test_exclusion_request_and_reason_must_name_the_published_views(project, tmp_path):
    from test_image_steps import request, start

    rid = start(project, tmp_path, "views")
    q = request(rid, "wedge.exclude", ids=["minus"], reason="drift")
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    rev = result.tasks[0].revision
    clean = tmp_path / "clean"
    bad = tmp_path / "bad"
    for directory in (clean, bad):
        storage.initialize(directory, "Receiver")
    path = _copy(project, rev, tmp_path)
    assert transfer.ingest(clean, path, assets=project)["state"] == "succeeded"
    for field, value in (("ids", ["plus"]), ("reason", "lost tracking")):
        for parts in (["requested"], ["effective"], ["requested", "effective"]):

            def change(
                row,
                engine,
                meta,
                assets,
                replace,
                parts=parts,
                field=field,
                value=value,
            ):
                for section in parts:
                    next(t for t in engine[section] if t["name"] == field)["value"] = (
                        value
                    )

            path = _copy(project, rev, tmp_path)
            _rebind(project, path, change)
            _reject(bad, path, project)


@pytest.mark.parametrize("operation", ["wedge.rigid-table", "wedge.coordinates"])
def test_intake_tables_replay_reported_physical_mapping(project, tmp_path, operation):
    from test_image_steps import request, start

    source = start(project, tmp_path, "fitted", rotate=True)
    params = (
        {"points_px": [[2.5, 3.0], [5.0, 8.0]]}
        if operation.endswith("coordinates")
        else {}
    )
    q = request(source, operation, **params)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    path = _copy(project, result.tasks[0].revision, tmp_path)
    dest = tmp_path / "dest"
    storage.initialize(dest, "Receiver")
    assert transfer.ingest(dest, path, assets=project)["state"] == "succeeded"

    def change(row, engine, meta, assets, replace):
        role = profiles.get(operation).products[0]
        blob = b'{"rows":[]}'
        meta["table_sha256"] = hashlib.sha256(blob).hexdigest()
        replace(role, blob)

    _rebind(project, path, change)
    with pytest.raises(ValueError, match="original physical mappings"):
        transfer.ingest(dest, path, assets=project, expected=storage.digest(path))


def test_prior_exclusions_do_not_authorize_new_omissions(project, tmp_path):
    from test_image_steps import load, request, start

    rev = start(project, tmp_path, "views")
    clean = tmp_path / "receiver"
    bad = tmp_path / "rejected"
    for dest in (clean, bad):
        storage.initialize(dest, "Receiver")

    def exclude(rid, uid, reason):
        q = request(rid, "wedge.exclude", ids=[uid], reason=reason)
        result = services.execute(
            project, q, expected=services.preview(project, q).receipt
        )
        assert result.state == "succeeded"
        return result.tasks[0].revision, result.publication

    first, group = exclude(rev, "minus", "drift")
    for mode in ("no-op", "already excluded", "both", "extra"):

        def change(row, engine, meta, assets, replace, mode=mode):
            if mode == "extra":
                row["views"][3]["exclusion"] = "unrequested removal"
            else:
                if mode == "no-op":
                    row["views"][1]["exclusion"] = None
                if mode == "both":
                    row["views"][1]["exclusion"] = "poor contrast"
                for settings in (engine["requested"], engine["effective"]):
                    for setting in settings:
                        if setting["name"] == "ids":
                            setting["value"] = (
                                ["repeat", "minus"] if mode == "both" else ["repeat"]
                            )
                        elif setting["name"] == "reason":
                            setting["value"] = "poor contrast"
            meta["ordered_ids"] = row["projection_ids"] = [
                v["id"] for v in row["views"] if v["exclusion"] is None
            ]

        path = _copy(project, first, tmp_path)
        _rebind(project, path, change)
        _reject(bad, path, project)

    second, results = exclude(group, "plus", "drift")
    for rid in (first, group, second, results):
        path = _copy(project, rid, tmp_path)
        received = transfer.ingest(
            clean, path, assets=project, expected=storage.digest(path)
        )
        assert received["state"] == "succeeded"
        current = load(clean, received["revision"])
        assert current.included == (
            ("plus", "center") if rid in (first, group) else ("center",)
        )
        assert current.views[2].exclusion == "poor contrast"
        assert len([a for a in current.assets if a.role.startswith("exclusion-")]) == (
            1 if rid in (first, group) else 2
        )

    def rewrite_prior(row, engine, meta, assets, replace):
        row["views"][1]["exclusion"] = "modified first reason"

    path = _copy(project, results, tmp_path)
    _rebind(project, path, rewrite_prior)
    _reject(bad, path, project, portable=False)

    def recast(row, engine, meta, assets, replace):
        role = "exclusion-000001.json"
        record = json.loads((project / assets[role]["path"]).read_bytes())
        record["request"]["ids"] = ["repeat"]
        record["request"]["reason"] = "poor contrast"
        replace(role, (storage.encode(record) + "\n").encode())

    path = _copy(project, group, tmp_path)
    _rebind(project, path, recast)
    _reject(bad, path, project, portable=False)

    for rid, index, parent in (
        (second, 0, second),
        (second, 0, group),
        (results, 1, results),
        (results, 1, second),
        (results, 1, rev),
        (results, 0, group),
    ):

        def cycle(row, engine, meta, assets, replace, index=index, parent=parent):
            previous = None
            for n in range(index, 2):
                role = f"exclusion-{n + 1:06d}.json"
                change = json.loads((project / assets[role]["path"]).read_bytes())
                if n == index:
                    change["parent"] = parent
                else:
                    change["previous_sha256"] = previous
                replace(role, (storage.encode(change) + "\n").encode())
                previous = assets[role]["sha256"]

        path = _copy(project, rid, tmp_path)
        _rebind(project, path, cycle)
        _reject(bad, path, project, portable=False)


@pytest.mark.parametrize(
    ("kind", "op", "field"),
    (
        ("views", "wedge.stack", "stack_ids"),
        ("fitted", "wedge.resample", "aligned_ids"),
    ),
)
def test_stored_stack_must_match_a_complete_prior_selection(
    project, tmp_path, kind, op, field
):
    from test_image_steps import load, process, start

    initial = start(project, tmp_path, kind)
    made = process(project, initial, op)
    clean = tmp_path / "clean"
    rejected = tmp_path / "bad"
    for dest in (clean, rejected):
        storage.initialize(dest, "Receiver")

    def reinsert(row, engine):
        row[field] = [v["id"] for v in row["views"]]

    path = _copy(project, made, tmp_path)
    _rewrite(path, reinsert, new_receipt=True)
    _reject(rejected, path, project)

    edited = process(
        project, made, "wedge.exclude", ids=["minus", "plus"], reason="lost focus"
    )
    path = _copy(project, edited, tmp_path)
    received = transfer.ingest(
        clean, path, assets=project, expected=storage.digest(path)
    )
    member = load(clean, received["revision"])
    assert member.included == ("center",)
    assert getattr(member, field) == load(project, initial).included

    def partial(row, engine, meta, assets, replace):
        row[field] = ["plus", "center"]

    _rebind(project, path, partial)
    _reject(rejected, path, project)


@pytest.mark.parametrize(
    ("kind", "operation", "role"),
    [
        ("movies", "wedge.integrate", "sum-0001.mrc"),
        ("views", "wedge.stack", "stack.mrc"),
        ("fitted", "wedge.resample", "aligned.mrc"),
    ],
)
def test_generated_projection_headers_survive_gather_and_exclusion(
    project, tmp_path, kind, operation, role
):
    import struct

    from test_image_steps import process, request, start

    initial = start(project, tmp_path, kind)
    q = request(initial, operation)
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    later = process(
        project, result.publication, "wedge.exclude", ids=["minus"], reason="drift"
    )
    bad = tmp_path / "bad"
    storage.initialize(bad, "Receiver")
    for rid in (result.tasks[0].revision, result.publication, later):
        for offset in (76, 80, 84, 216, 220):

            def alter(row, engine, meta, assets, replace, offset=offset):
                raw = bytearray((project / assets[role]["path"]).read_bytes())
                if offset == 220:
                    struct.pack_into("<i", raw, offset, 123)
                else:
                    struct.pack_into("<f", raw, offset, 55.25)
                replace(role, bytes(raw))

            path = _copy(project, rid, tmp_path)
            _rebind(project, path, alter)
            _reject(bad, path, project, portable=False)


def test_view_products_keep_intake_and_job_roles_on_transfer(project, tmp_path):
    from test_image_steps import request, start

    rid = start(project, tmp_path, "views")
    q = request(rid, "wedge.exclude", ids=["minus"], reason="drift")
    result = services.execute(project, q, expected=services.preview(project, q).receipt)
    assert result.state == "succeeded"
    bad = tmp_path / "rejected"
    storage.initialize(bad, "Receiver")

    stacking = request(result.publication, "wedge.stack")
    assembled = services.execute(
        project, stacking, expected=services.preview(project, stacking).receipt
    )
    assert assembled.state == "succeeded"
    task = _copy(project, assembled.tasks[0].revision, tmp_path)

    def input_cycle(row, engine, meta, assets, replace):
        role = "exclusion-000001.json"
        data = json.loads((project / assets[role]["path"]).read_bytes())
        data["parent"] = result.publication
        replace(role, (storage.encode(data) + "\n").encode())

    _rebind(project, task, input_cycle)
    _reject(bad, task, project, portable=False)

    def swap(row, engine):
        row.update(
            json.loads(json.dumps(row).replace('"intake.json"', '"ledger.json"'))
        )
        del engine["effective"][-2:]
        first, last = row["views"][0], row["views"][-1]
        for key in ("image", "plane_sha256"):
            first[key], last[key] = last[key], first[key]

    def rename(outputs):
        next(r for r in outputs if r["role"] == "record.json")["role"] = "other.json"

    for rev in (result.tasks[0].revision, result.publication):
        path = _copy(project, rev, tmp_path)
        _rewrite(path, swap, change_outputs=rename)
        _reject(bad, path, project)


@pytest.mark.parametrize(
    ("kind", "operation", "role"),
    [
        ("movies", "wedge.integrate", "sum-0001.mrc"),
        ("views", "wedge.stack", "stack.mrc"),
        ("fitted", "wedge.resample", "aligned.mrc"),
    ],
)
def test_missing_generated_image_keeps_file_and_section_evidence(
    project, tmp_path, kind, operation, role
):
    from test_image_steps import request, start

    initial = start(project, tmp_path, kind)
    req = request(initial, operation)
    result = services.execute(
        project, req, expected=services.preview(project, req).receipt
    )
    assert result.state == "succeeded"
    good, bad = tmp_path / "good", tmp_path / "bad"
    for dst in (good, bad):
        storage.initialize(dst, "Partial readback")
    for label, revision in (
        ("task", result.tasks[0].revision),
        ("set", result.publication),
    ):
        path = _copy(project, revision, tmp_path)
        original = snapshot.read(path).members["setB"].resources()[role]
        for missing in ((role,), (role, "intake.json")):
            partial = _except_roles(
                project, path, tmp_path / f"safe-{label}-{len(missing)}", *missing
            )
            imported = transfer.ingest(
                good, path, assets=partial, expected=storage.digest(path)
            )
            assert imported["state"] == "succeeded"
            with storage.transaction(good, reading=True) as db:
                loaded = metadata.load(db, imported["revision"]).members["setB"]
            assert {a.role for a in loaded.assets if a.locator == "unresolved"} == set(
                missing
            )

        def stale(row, engine, meta, assets, replace, original=original):
            raw = bytearray((project / original.path).read_bytes())
            raw[-1] ^= 1
            replace(role, raw)

        _rebind(project, path, stale)
        partial = _except_roles(project, path, tmp_path / f"stale-{label}", role)
        _reject(bad, path, partial, portable=False)
        path = _copy(project, revision, tmp_path)
        _rebind(project, path, lambda row, *_: row.update(stage="context"))
        _reject(bad, path, project)
    path = _copy(project, result.tasks[0].revision, tmp_path)

    def ledger(row, engine, meta, assets, replace):
        meta["measurements"]["plane_sha256"][role][0] = "9" * 64

    _rebind(project, path, ledger)
    partial = _except_roles(project, path, tmp_path / "wrong-planes", role)
    _reject(bad, path, partial, portable=False)


@pytest.mark.parametrize("kind", ["fitted", "resampled"])
def test_partial_projection_has_known_geometry_and_history(project, tmp_path, kind):
    from test_image_steps import process, start

    revision = process(
        project,
        start(project, tmp_path, kind),
        "wedge.exclude",
        ids=["minus"],
        reason="focus",
    )
    rejected = tmp_path / "rejected"
    storage.initialize(rejected, "Project")

    def extra(row, *_):
        row["history"].append(
            science.Treatment(
                operation="ctf",
                state="applied",
                model="phase flip",
                branch="unweighted",
            ).model_dump(mode="json")
        )

    def changed(row, *_):
        row["views"][0]["nominal_deg"] += 0.001

    for i, change in enumerate((extra, changed)):
        path = _copy(project, revision, tmp_path)
        _rebind(project, path, change)
        partial = _except_roles(project, path, tmp_path / f"files-{i}", "intake.json")
        _reject(rejected, path, partial, portable=False)


@pytest.mark.parametrize("tiff", [False, True])
def test_missing_gain_still_decodes_supplied_movies(
    project, tmp_path, tiff, monkeypatch
):
    from entry_fixtures import frame
    from test_image_steps import load, request, start

    from wedgetomo import intake_pixels, pixelio

    original = start(project, tmp_path, "movies", tiff=tiff)
    req = request(original, "wedge.integrate", binning=2)
    result = services.execute(
        project, req, expected=services.preview(project, req).receipt
    )
    assert result.state == "succeeded"
    real_frames = intake_pixels.frames
    seen = set()

    def observe(*args):
        for plane in real_frames(*args):
            seen.add(plane.astype("<f4").tobytes())
            yield plane

    def unavailable(name):
        raise ImportError(name)

    monkeypatch.setattr(intake_pixels, "frames", observe)
    # The excluded repeat also has an original movie and must be decoded.
    expected = {frame(i, t).astype("<f4").tobytes() for i in range(4) for t in range(3)}
    for rid in (result.tasks[0].revision, result.publication):
        path = _copy(project, rid, tmp_path)
        checksum = storage.digest(path)
        partial = _except_roles(project, path, tmp_path / rid, "gain.mrc")
        target = tmp_path / f"receiver-{rid}"
        storage.initialize(target, "Partial transfer")
        if tiff:
            with monkeypatch.context() as ctx:
                ctx.setattr(pixelio, "import_module", unavailable)
                with pytest.raises(ValueError, match="Install the detectors extra"):
                    transfer.ingest(target, path, assets=partial, expected=checksum)
            with storage.transaction(target, reading=True) as db:
                assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0

        seen.clear()
        received = transfer.ingest(target, path, assets=partial, expected=checksum)
        assert received["state"] == "succeeded"
        assert seen == expected
        member = load(target, received["revision"])
        assert [a.role for a in member.assets if a.locator == "unresolved"] == [
            "gain.mrc"
        ]
        preview = services.preview(target, request(received["revision"], "wedge.stack"))
        assert not preview.eligible
        assert "ASSET_UNAVAILABLE" in {f.code for f in preview.members[0].findings}


@pytest.mark.parametrize("recover_assembly", [False, True])
def test_missing_movie_sum_can_be_checked_in_either_direction(
    project, tmp_path, recover_assembly
):
    from test_image_steps import process, start

    movies = start(project, tmp_path, "movies")
    views = process(project, movies, "wedge.integrate", binning=2)
    stacked = process(project, views, "wedge.stack")
    path = _copy(project, stacked, tmp_path)
    member = snapshot.read(path).members["setB"]
    view = next(v for v in member.views if v.id in member.stack_ids)
    role = member.stack if recover_assembly else view.image
    missing = (
        view.image,
        "intake.json",
        member.stack if recover_assembly else view.frames.movie,
    )
    good, bad = tmp_path / "good", tmp_path / "bad"
    for dst in (good, bad):
        storage.initialize(dst, "Recoverable omission")
    partial = _except_roles(project, path, tmp_path / "safe", *missing)
    imported = transfer.ingest(
        good, path, assets=partial, expected=storage.digest(path)
    )
    assert imported["state"] == "succeeded"

    def changed(row, engine, meta, assets, replace):
        raw = bytearray((project / member.resources()[role].path).read_bytes())
        raw[-1] ^= 1
        replace(role, raw)

    _rebind(project, path, changed)
    partial = _except_roles(project, path, tmp_path / "wrong", *missing)
    _reject(bad, path, partial, portable=False)


def test_nested_residual_evidence_is_numerically_possible():
    from wedgetomo.tilt_control import check_residuals

    values = dict(
        peak_error=0.0001,
        rms_error=1e-5,
        interior_rms_error=1e-5,
        anchor_rms_error=1e-5,
    )
    check_residuals((68, 54, 18), values)
    for wrong in (
        dict(rms_error=0.0, interior_rms_error=0.0, anchor_rms_error=0.0),
        dict(rms_error=1e-8),
        dict(interior_rms_error=1e-9),
        dict(anchor_rms_error=0.0002),
    ):
        with pytest.raises(ValueError):
            check_residuals((68, 54, 18), {**values, **wrong})
