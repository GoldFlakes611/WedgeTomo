"""Routine readers reuse verified revisions. Consequential checks stay independent."""

from collections import Counter
from pathlib import Path

import pytest
from test_image_steps import load, request, start
from test_services import install, request_for

from wedgetomo import metadata, profiles, requests, services, storage


@pytest.fixture
def reads(project, monkeypatch):
    counts = Counter()
    array = metadata._array
    opening = Path.open

    def block(*args):
        counts["blocks"] += 1
        return array(*args)

    def count(path, *args, **kwargs):
        if path.is_relative_to(project / "objects"):
            counts["managed"] += 1
        if path.is_relative_to(project) and path.suffix == ".wtmd":
            counts["snapshot"] += 1
        return opening(path, *args, **kwargs)

    monkeypatch.setattr(metadata, "_array", block)
    monkeypatch.setattr(Path, "open", count)
    return counts


def test_unchanged_preview_reuses_only_verified_values(project, tmp_path, reads):
    revision = install(project, tmp_path / "fixture")
    req = request_for(revision)
    reads.clear()
    before = services.preview(project, req)
    assert before.eligible == ["s1", "s2"] and reads["blocks"] == 5
    assert reads["managed"] > 0
    expected = before.model_copy(deep=True)
    before.members[0].availability.clear()
    before.members[1].findings.clear()
    reads.clear()
    for _ in range(2):
        assert services.preview(project, req) == expected
        assert not reads
    new = request_for(revision, series=("s2",), points_px=[[31.5, 30.0]])
    changed = services.preview(project, new)
    assert changed.eligible == ["s2"] and changed.receipt != expected.receipt
    assert reads["blocks"] == 3
    reads.clear()
    saved = services.execute(project, req, expected=expected.receipt, save=True)
    assert saved.tasks and reads["blocks"] >= 5 and reads["managed"] > 0


def test_listing_leaves_models_for_explicit_inspection(project, tmp_path, reads):
    revision = install(project, tmp_path / "fixture")
    reads.clear()
    table = metadata.inspect(project)
    assert table["publications"][0]["state"] == "verified"
    assert reads == {"snapshot": 1}
    reads.clear()
    assert metadata.inspect(project) == table
    assert not reads
    with storage.transaction(project, reading=True) as db:
        metadata.check(db)
    # The two fits share both exposure blocks. Only s2 has a local grid.
    assert reads["blocks"] == 3
    path = project / table["publications"][0]["path"]
    path.rename(tmp_path / "moved.wtmd")
    assert metadata.inspect(project)["publications"][0]["state"] == "missing"
    (tmp_path / "moved.wtmd").rename(path)
    assert metadata.inspect(project) == table
    assert reads["snapshot"] == 1
    assert metadata.inspect(project, revision, "s2")["loaded_blocks"] == 3


def test_missing_or_changed_images_force_fresh_validation(project, tmp_path, reads):
    revision = start(project, tmp_path, "views")
    req = request(revision, "wedge.stack")
    m = load(project, revision)
    selected = next(v for v in m.views if v.id in m.included)
    path = project / m.resources()[selected.image].path
    valid = services.preview(project, req)
    assert valid.eligible
    reads.clear()
    assert services.preview(project, req) == valid and not reads
    moved = tmp_path / "image.mrc"
    path.rename(moved)
    try:
        missing = services.preview(project, req)
        assert not missing.eligible
        assert missing.members[0].availability[selected.image] == "missing"
        # Accidental replacement by another section of the same dimensions.
        other = next(v for v in m.views if v.image and v.image != selected.image)
        data = (project / m.resources()[other.image].path).read_bytes()
        assert len(data) == moved.stat().st_size
        path.write_bytes(data)
        wrong = services.preview(project, req)
        assert not wrong.eligible
        assert wrong.members[0].availability[selected.image] == "damaged"
        with pytest.raises(requests.Refused, match="stale"):
            services.execute(project, req, expected=valid.receipt, save=True)
    finally:
        moved.replace(path)
    reads.clear()
    assert services.preview(project, req) == valid and reads["managed"] > 0


def test_invalid_build_cannot_reuse_eligible_preview(
    project, tmp_path, monkeypatch, reads
):
    revision = start(project, tmp_path, "views")
    req = request(revision, "wedge.stack")
    valid = services.preview(project, req)
    assert valid.eligible
    reads.clear()
    assert services.preview(project, req) == valid and not reads
    changed = req.model_copy(update={"build": "unknown"})
    result = services.preview(project, changed)
    assert not result.eligible and result.receipt != valid.receipt
    assert any(f.code == "UNVERIFIED_BUILD" for f in result.members[0].findings)
    monkeypatch.setattr(profiles, "ADAPTER", "proposed-next-profile")
    check = services.preview(project, req)
    assert check.receipt != valid.receipt and check.eligible


def test_executable_check_reuses_unchanged_bytes_and_detects_upgrade(
    tmp_path, monkeypatch
):
    file = tmp_path / "example-reader"
    file.write_text("#!/bin/sh\nexit 0\n")
    file.chmod(0o700)
    expected = storage.digest(file)
    descriptor = profiles.Binary(
        name=file.name, variable="WEDGE_EXAMPLE_TOOL", sha256=expected
    )
    monkeypatch.setenv("WEDGE_EXAMPLE_TOOL", str(file))
    observed = []

    def count(path):
        observed.append(path)
        return storage.digest(path)

    monkeypatch.setattr(profiles, "digest", count)
    for _ in range(2):
        assert profiles.identify(descriptor).state == "verified"
    assert observed == [file]
    file.write_text("#!/bin/sh\nexit 1\n")
    assert profiles.identify(descriptor).state == "different-build"
    assert observed == [file, file]
    file.unlink()
    assert profiles.identify(descriptor).state == "missing"


def test_repeated_detector_previews_still_check_decoder_and_eligibility(
    project, tmp_path, monkeypatch, reads
):
    from wedgetomo import intake

    revision = start(project, tmp_path, "movies", tiff=True)
    req = request(revision, "wedge.integrate")
    initial = services.preview(project, req)
    assert initial.eligible
    reads.clear()
    assert services.preview(project, req) == initial and not reads

    def unavailable(*args):
        raise ValueError("required image decoder is unavailable")

    with monkeypatch.context() as change:
        change.setattr(intake, "readers", unavailable)
        blocked = services.preview(project, req)
        assert not blocked.eligible
        assert reads["managed"] > 0
        assert any("decoder" in v.consequence for v in blocked.members[0].findings)
    assert services.preview(project, req) == initial
