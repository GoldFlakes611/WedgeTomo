"""A missing or changed input must be caught before launching the first worker."""

import shutil
import time

import numpy as np
import pytest
from test_stage4_geometry import specimen

from wedgetomo import execution, projections, relion_job, relion_plan, science, tilt_job


@pytest.fixture
def prepared_sections(tmp_path, monkeypatch):
    scene = specimen(pitch=4)
    run = relion_plan.Run(
        tilt_job.Parameters(scene.frame, scene.angles, 128),
        scene.views,
        science.Optics(voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.1),
    )
    run.check()
    work = tmp_path / "private"
    work.mkdir()
    (work / "run.log").touch()
    ctx = execution.Execution(
        tmp_path,
        "a" * 32,
        work,
        -1,
        {"commands": [["unused"]], "outputs": [[relion_plan.NATIVE]]},
        time.monotonic() + 120,
    )
    # Exercise only staging and the last input check. Never run a worker here.
    ctx.check = lambda: None

    def forbidden(*args, **kwargs):
        pytest.fail("reached native launch with a changed or missing input")

    monkeypatch.setattr(execution.subprocess, "Popen", forbidden)
    writer = projections.Writer(work, ctx.check)
    y, x = np.indices(scene.frame.xy[::-1])
    writer.stack(
        tilt_job.INPUT,
        "aligned",
        scene.frame,
        len(run.views),
        ((i * 2000000 + 1000 * y + x).astype("<f4") for i in range(len(run.views))),
    )
    relion_job._stage(ctx, run, writer)
    return ctx


@pytest.mark.parametrize("damage", ["missing", "other view", "truncated", "ledger"])
def test_changed_projection_before_first_native_launch(prepared_sections, damage):
    ctx = prepared_sections
    first = ctx.directory / relion_plan.name(0)
    if damage == "missing":
        first.unlink()
    elif damage == "other view":
        shutil.copyfile(ctx.directory / relion_plan.name(1), first)
    elif damage == "truncated":
        path = ctx.directory / relion_plan.VIEWS
        path.write_bytes(path.read_bytes()[:-71])
    else:
        (ctx.directory / relion_plan.LEDGER).write_text("{}\n")
    with pytest.raises(ValueError, match="staged|missing"):
        ctx.run()
    assert ctx.index == 0 and not ctx.log_text()


def test_generated_inputs_become_whole_file_receipts(prepared_sections, monkeypatch):
    from wedgetomo.storage import digest

    ctx = prepared_sections
    stack = tilt_job.INPUT
    ctx.expected[stack] = digest(ctx.directory / stack)
    files = {p.name: digest(p) for p in ctx.directory.iterdir() if p.name != "run.log"}
    assert len(files) == len(ctx.expected) == 15
    ctx._preflight()
    assert not ctx.expected
    assert {k: r[-1] for k, r in ctx.receipts.items()} == files
    seen = []

    def measure(file):
        seen.append(file.name)
        return digest(file)

    monkeypatch.setattr(execution, "digest", measure)
    ctx._preflight()
    assert sorted(seen) == sorted(files)
    first = ctx.directory / relion_plan.name(0)
    shutil.copyfile(ctx.directory / relion_plan.name(1), first)
    with pytest.raises(ValueError, match="staged file changed after"):
        ctx.check_receipts()
    with pytest.raises(ValueError, match="staged file changed before"):
        ctx._preflight()


@pytest.mark.parametrize("change", ["header", "order", "cut", "trailing", "copy"])
def test_generated_and_original_checksums(tmp_path, change):
    from wedgetomo import pixelio, storage

    ctx = execution.Execution(
        tmp_path, "a" * 32, tmp_path, -1, {}, time.monotonic() + 60
    )
    p = tmp_path / "movie.mrc"
    planes = np.arange(3 * 9 * 17, dtype="<f4").reshape(3, 9, 17)
    pixelio.write_stack(p, (17, 9), 3, 2.5, planes, bind=ctx.bind_stack)
    assert ctx.expected[p.name].digest(p) == storage.digest(p)
    if change == "header":
        with p.open("r+b") as stream:
            stream.seek(40)
            stream.write(np.float32(59.5).tobytes())
    elif change == "order":
        with p.open("r+b") as stream:
            stream.seek(1024)
            stream.write(planes[::-1].tobytes())
    elif change == "cut":
        p.write_bytes(p.read_bytes()[:-1])
    elif change == "trailing":
        with p.open("ab") as stream:
            stream.write(b"\n")
    else:
        # A direct source copy must match the original whole-file digest.
        ctx.expected[p.name] = storage.digest(p)
        p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match="staged"):
        ctx._preflight()
