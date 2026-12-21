"""Fresh, real M0 probe using known detector drift, no alignment solver."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from phantom import digest, generate

from wedgetomo.geometry import errors, measure, project, read_mrc, require, spot
from wedgetomo.readers import (
    Row,
    check_log,
    check_reader,
    check_stack,
    stage_reader,
    volume_path,
)


def reject(fn):
    try:
        fn()
    except ValueError as e:
        return str(e)
    raise AssertionError("bad variant passed")


def main(out):
    m = generate(out, oracle=True)
    for line in (
        (Path(__file__).resolve().parents[1] / "evidence/M0/fixture.sha256")
        .read_text()
        .splitlines()
    ):
        sha, name = line.split()
        require(digest((out / name).read_bytes()) == sha, f"unexpected fixture {name}")
    drift = json.loads((out / "drift.json").read_text())
    raw = read_mrc(out / "raw.mrc", (32, 160, 160))
    stack = read_mrc(out / "oracle.mrc", (31, 160, 160))
    landmarks = m["landmarks_A"]
    views = {v["id"]: v for v in m["views"]}
    rows = []
    expected = {}
    raw_error = 0.0
    for uid in m["selection"]:
        v = views[uid]
        plane = raw[v["section"]]
        raw_error = max(
            raw_error, *[spot(plane, point, 0.6) for point in v["tracks_px"]]
        )
        dx, dy = drift[uid]
        expected[uid] = digest(np.roll(plane, (-dy, -dx), axis=(0, 1)).tobytes())
        rows.append(Row(uid, v["angle_deg"], v["pre_exposure_e_A2"], v["defocus_A"]))

    def validate(data, order=rows):
        return check_stack(data, order, expected, landmarks)

    results = dict(
        raw_max_px=raw_error, aligned_max_px=validate(stack), ordered_hashes=expected
    )
    results["worst_projection"] = max(
        (
            (spot(plane, project(point, row.angle), 0.8), row.uid, i)
            for plane, row in zip(stack, rows, strict=True)
            for i, point in enumerate(landmarks)
        )
    )
    results["worst_raw"] = max(
        (
            (spot(raw[v["section"]], point, 0.6), v["id"], i)
            for v in views.values()
            if not v["exclusion"]
            for i, point in enumerate(v["tracks_px"])
        )
    )
    results["controls"] = {
        "association": reject(lambda: validate(stack, rows[::-1])),
        "missing": reject(lambda: validate(stack[:-1])),
        "wrong_plane": reject(lambda: validate(stack[::-1])),
        "sign": reject(
            lambda: validate(
                stack, [Row(r.uid, -r.angle, r.exposure, r.defocus) for r in rows]
            )
        ),
        "scale": reject(
            lambda: check_stack(stack, rows, expected, np.array(landmarks) * 1.1)
        ),
    }
    for engine in ["imod", "relion"]:
        d = out / engine
        d.mkdir()
        shutil.copyfile(out / "oracle.mrc", d / "aligned.mrc")
        argv = stage_reader(d, engine, rows, oracle=True)
        check_reader(d, engine, rows, expected)
        proc = subprocess.run(
            argv,
            cwd=d,
            text=True,
            input=(d / "tilt.in").read_text() if engine == "imod" else "",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
        (d / "log").write_text(proc.stdout)
        proc.check_returncode()
        check_log(engine, proc.stdout, rows)
        check_reader(d, engine, rows, expected)
        validate(read_mrc(d / "aligned.mrc", (31, 160, 160)))
        path = d / volume_path(engine)
        results[engine] = dict(
            argv=argv,
            sha256=digest(path.read_bytes()),
            **measure(path, engine, landmarks),
        )
    results["pair"] = errors(
        results["imod"]["positions_A"], results["relion"]["positions_A"]
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
