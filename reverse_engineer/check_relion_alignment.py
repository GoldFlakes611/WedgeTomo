"""Check R1 references against the pinned tree. Optional --probe uses simulated backends."""
import ast
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "external_source/relion"
REV = "e7823d2650c1ee752f819f27ab173c1839a05b47"
P = "src/tomography_python_programs/"
PREFIXES = {"P/": P, "A/": P + "align_tilt_series/", "J/": "src/jaz/"}


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=REPO)


def check_scope(path, source, scope, lo, hi):
    if scope == "-":
        return
    if path.endswith(".py"):
        node = ast.parse(source)
        for name in scope.split("."):
            node, = [n for n in node.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                     and n.name == name]
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        assert start <= lo <= hi <= node.end_lineno, scope
    else:  # The cited out-of-class C++ definitions have unindented closing braces.
        lines = source.splitlines()
        start, = [i for i, s in enumerate(lines, 1)
                  if re.match(r"^\w[\w <>:&*]*\s+" + re.escape(scope) + r"\(", s)]
        end = lines.index("}", start) + 1
        assert start <= lo <= hi <= end, scope


def check():
    doc = (ROOT / "RELION_ALIGNMENT.md").read_text()
    assert REV in doc and git("rev-parse", "HEAD").decode().strip() == REV, "revision"
    blocks = re.findall(r"^```evidence\n(.*?)^```$", doc, re.M | re.S)
    assert blocks and len(blocks) == doc.count("```evidence"), "missing evidence block"
    rows = "".join(blocks).splitlines()
    files, ids, errors, excerpts = {}, set(), [], []
    anchors = 0
    for row in rows:
        try:
            loc, scope, *terms = row.split(" | ")
            key, path, a, b = re.fullmatch(r"(E\d{2,3}) ([^: ]+):(\d+)-(\d+)", loc).groups()
            assert key not in ids and terms and all(terms), "duplicate ID or empty anchor"
            ids.add(key)
            path = PREFIXES.get(path[:2], path[:2]) + path[2:]
            if path not in files:
                blob = git("show", REV + ":" + path)
                assert (REPO / path).read_bytes() == blob, "local changes in cited source"
                files[path] = blob.decode()
            source = files[path]
            lines, lo, hi = source.splitlines(), int(a), int(b)
            assert 1 <= lo <= hi <= len(lines), "range"
            check_scope(path, source, scope, lo, hi)
            excerpt = "\n".join(lines[lo-1:hi])
            for term in terms:
                assert term in excerpt, f"missing {term!r}"
            excerpts.append(excerpt)
            anchors += len(terms)
        except Exception as exc:
            errors.append(f"{row} -> {type(exc).__name__} {exc}")
    body = re.sub(r"^```evidence\n.*?^```$", "", doc, flags=re.M | re.S)
    body = re.sub(r"<summary>.*?</summary>", "", body)
    cited = set(re.findall(r"\bE\d{2,3}\b", body))
    for first, last in re.findall(r"\bE(\d{2,3})–E(\d{2,3})\b", body):
        assert int(first) < int(last), (first, last)
        cited.update(f"E{n:02}" for n in range(int(first), int(last)+1))
    if cited != ids:
        errors.append(f"unmatched evidence IDs {sorted(cited ^ ids)}")
    labels = set(re.findall(r"\brln[A-Z]\w+", doc))
    for label in labels:
        if not re.search(r"\b" + label + r"\b", "\n".join(excerpts)):
            errors.append(f"uncovered STAR label {label}")
    if errors:
        raise SystemExit("\n".join(errors))
    # Parse the registration separately from literal matching, including on Python 3.10.
    try:
        import tomllib
    except ImportError:
        from pip._vendor import tomli as tomllib
    target = tomllib.loads(files["pyproject.toml"])["project"]["scripts"]["relion_tomo_align_tilt_series"]
    assert target == "tomography_python_programs.align_tilt_series:cli"
    for helper in ("abort_job_if_necessary", "tilt_series_alignment_parameters_to_relion_projection_matrices"):
        hit, = git("grep", "-h", helper, REV, "--", P).decode().splitlines()
        assert hit.startswith("def " + helper + "(")
    print(f"{len(rows)} references, {len(files)} files, {anchors} literals, "
          f"{len(labels)} STAR labels, 1 registration, 0 invalid, 0 unchecked")
    return target


def probe(entry):
    """Run the actual Typer callbacks, STAR/MRC I/O and conversions in scratch space."""
    import importlib
    from importlib.metadata import version
    import mrcfile
    import numpy as np
    import pandas as pd
    import starfile
    from typer.main import get_command
    from typer.testing import CliRunner

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPO / "src"))
    a, i = "lil_aretomo", "yet_another_imod_wrapper"
    for name in [a, a+".utils", i, i+".utils", i+".utils.etomo", i+".utils.io", i+".utils.xf"]:
        sys.modules[name] = ModuleType(name)
    calls, xf_reads = [], []
    aln = pd.DataFrame(dict(TX=[3.5, -4, 6], TY=[-1.25, 3, 2],
                            TILT=[-25, 4, 30], ROT=[37, -8, 5]))
    offset = 1.5
    fault = None
    fail = set()

    def launch(mode, kw):
        calls.append((mode, kw))
        if kw["basename"] in fail:
            raise RuntimeError("synthetic failure")
        return SimpleNamespace(aln_file="a", xf_file="x", tlt_file="t", align_log_file="l")

    def xf(path, **kw):
        assert path == "x"
        xf_reads.append(kw)
        if kw:
            return SimpleNamespace(in_plane_rotations=aln.ROT.values[:1] if fault == "oneZ" else aln.ROT.values)
        if fault == "labeled":
            return SimpleNamespace(specimen_shifts=aln[["TX", "TY"]])
        xy = aln[["TX", "TY"]].values
        return SimpleNamespace(specimen_shifts={"flat": xy[0], "row": xy[:1]}.get(fault, xy))

    sys.modules[a].align_tilt_series = lambda **k: launch("A", k)
    sys.modules[a+".utils"].read_aln = lambda f: {"a": aln}[f]
    sys.modules[i].align_tilt_series_using_fiducials = lambda **k: launch("F", k)
    sys.modules[i].align_tilt_series_using_patch_tracking = lambda **k: launch("P", k)
    et = sys.modules[i+".utils.etomo"]
    et.EtomoOutput = object
    et.get_tilt_angle_offset = lambda f: {"l": offset}[f]
    et.get_input_tilt_axis_rotation_angle = lambda f: {"l": 67.5}[f]
    sys.modules[i+".utils.io"].read_tlt = lambda f: {"t": np.array(
        [-23, 5, 31] if fault == "integer" else [-23.5, 5.5, 31.5])}[f]
    sys.modules[i+".utils.xf"].XF = SimpleNamespace(from_file=xf)
    mod, name = entry.split(":")
    cli = getattr(importlib.import_module(mod), name)
    routes = {"A": ["AreTomo"], "F": ["IMOD:fiducials", "--nominal-fiducial-diameter-nanometers", "8.5"],
              "P": ["IMOD:patch-tracking", "--patch-size-nanometers", "13.79", "--patch-overlap-percentage", "33.7"]}
    commands = get_command(cli).commands
    assert set(commands) == {v[0] for v in routes.values()}
    flags = set()
    for route in routes.values():
        params = commands[route[0]].params
        options = {s for p in params for s in p.opts+p.secondary_opts}
        required = {p.opts[0] for p in params if p.required}
        assert required == {"--tilt-series-star-file", "--output-directory", *route[1::2]}
        flags.update(options)
        expected = {"--tilt-series-star-file", "--output-directory", "--tomogram-name", "--pipeline_control"}
        assert options == expected | (set(route[1::2]) or {"--gpu", "--sample-thickness-nanometers",
                                      "--do-tilt-angle-offset-correction", "--no-do-tilt-angle-offset-correction"})
    documented = set(re.findall(r"--[a-z][\w-]*", (ROOT / "RELION_ALIGNMENT.md").read_text()))
    assert documented - {"--probe", "--help"} == flags, documented ^ flags

    def run(mode, job, *extra, control=True, error=None, source="in/set.star"):
        calls.clear()
        xf_reads.clear()
        out = Path(job)
        args = routes[mode] + ["--tilt-series-star-file", source, "--output-directory", job, *extra]
        result = CliRunner().invoke(cli, args + (["--pipeline_control", "elsewhere"] if control else []))
        assert (result.exit_code == 0) == (error is None), (result.output, result.exception)
        if error:
            assert type(result.exception).__name__ == error, result.exception
            if error == "ValidationError":
                assert "global_data" in str(result.exception) and "DataFrame" in str(result.exception)
        else:
            assert all((out/file).is_file() for file in ("log.txt", "log.html"))
        marker = "RELION_JOB_EXIT_" + ("FAILURE" if error else "SUCCESS")
        assert {f.name for f in out.glob("RELION_JOB_*")} == ({marker} if control else set())
        assert not Path("elsewhere").exists()
        return out / "aligned_tilt_series.star"

    def inputs(ids, p=2.5, filename="in/set.star"):
        starfile.write({"global": pd.DataFrame(dict(rlnTomoName=ids, rlnTomoTiltSeriesPixelSize=p,
            rlnTomoTiltSeriesStarFile=[f"in/{t}.star" for t in ids]))}, filename, overwrite=True)

    def read(path):
        return starfile.read(path, parse_as_string=["rlnTomoName"])

    with CliRunner().isolated_filesystem():
        Path("in").mkdir()
        inputs(["001"])
        images = np.arange(45, dtype=np.float32).reshape(3, 3, 5)
        for n, image in enumerate(images):
            mrcfile.write(f"{n}.mrc", image)
        mrcfile.write("complex.mrc", images[0].astype(np.complex64))
        with mrcfile.open("complex.mrc") as f:
            assert f.header.mode == 4
        assert np.iscomplexobj(mrcfile.read("complex.mrc"))
        for t in ("001", "B"):
            starfile.write({t: pd.DataFrame(dict(rlnMicrographName=["0.mrc", "1.mrc", "2.mrc"],
                rlnTomoNominalStageTiltAngle=[31, -27, 3], rlnTomoNominalTiltAxisAngle=[41, 90, 15],
                rlnMicrographPreExposure=[0, 3, 5]))}, f"in/{t}.star")
        for mode in routes:
            g = read(run(mode, mode))
            assert g.rlnTomoName.tolist() == ["001"] and "rlnEtomoDirectiveFile" not in g
            assert g.rlnTomoTiltSeriesStarFile[0] == f"{mode}/tilt_series/001.star"
            data = read(g.rlnTomoTiltSeriesStarFile[0])
            assert data.rlnMicrographName.tolist() == ["1.mrc", "2.mrc", "0.mrc"]
            assert data.rlnMicrographPreExposure.tolist() == [3, 5, 0]
            cols = ["rlnTomoXTilt", "rlnTomoYTilt", "rlnTomoZRot", "rlnTomoXShiftAngst", "rlnTomoYShiftAngst"]
            np.testing.assert_allclose(data[cols], [[0,-25,37,8.75,-3.125], [0,4,-8,-10,7.5], [0,30,5,15,5]])
            (actual, kw), = calls
            assert actual == mode and kw["pixel_size"] == 2.5 and kw["skip_if_completed"] is True
            assert kw["output_directory"] == Path(mode)/"external/001" and kw["basename"] == "001"
            assert kw["tilt_angles"].tolist() == [-27,3,31] and kw["nominal_rotation_angle"] == 41
            np.testing.assert_array_equal(kw["tilt_series"], images[[1,2,0]])
            if mode == "A":
                assert kw["sample_thickness_nanometers"] == 150 and kw["output_pixel_size"] == 20
                assert kw["correct_tilt_angle_offset"] is False and kw["do_local_alignments"] is False
                print("Typer", version("typer"), "omitted --gpu ->", kw["gpu_ids"])
                assert kw["gpu_ids"] == {"0.9.0": [], "0.17.4": None}[version("typer")]
            else:
                assert xf_reads == [{"initial_tilt_axis_rotation_angle": 67.5}, {}]
                if mode == "F":
                    assert kw["fiducial_size"] == 8.5
                else:
                    assert kw["patch_size"] == 137 and kw["patch_overlap_percentage"] == 33.7
            run(mode, "named"+mode, "--tomogram-name", "001", error="ValidationError")
            assert not calls
            fail.add("001")
            assert read(run(mode, mode)).rlnTomoName.tolist() == ["001"]
            assert len(calls) == (0 if mode == "F" else 1)
            fail.clear()
        path = read(run("P", "IMOD:patch")).rlnTomoTiltSeriesStarFile[0]
        assert path == "IMOD:patch/tilt_series/001.star" and Path(path).is_file()
        for mode in ("F", "P"):
            fault = "labeled"
            df = read(read(run(mode, mode+fault)).rlnTomoTiltSeriesStarFile[0])
            assert df.rlnMicrographName[0] == "1.mrc" and df[cols[-2:]].values[0].tolist() == [-10, 7.5]
            for fault, error in [("oneZ", None), ("flat", None), ("row", "ValueError"), ("integer", "UFuncTypeError")]:
                result = run(mode, mode+fault, error=error)
                if error:
                    assert not result.exists()
                    continue
                df = read(read(result).rlnTomoTiltSeriesStarFile[0])
                assert len(df) == 3
                if fault == "oneZ":
                    assert df.rlnTomoZRot.tolist() == [37]*3
                else:
                    assert df[cols[-2:]].values.tolist() == [[8.75, -3.125]]*3
        fault = None
        print("IMOD: DataFrame reindexed, singleton Z and flat XY broadcast, one-row XY and integer TLT failed")
        inputs(["001"], 4, "in/int.star")
        original = aln
        expected = {"1.26.1": [-88, -108], "2.4.6": [168, 148]}[version("numpy")]
        for dtype, target in [(np.int8, expected), (np.float64, [168, 148])]:
            aln = original.assign(TX=np.array([42, -4, 6], dtype), TY=np.array([37, 3, 2], dtype))
            for mode in routes:
                g = read(run(mode, mode+dtype.__name__, source="in/int.star"))
                assert isinstance(calls[0][1]["pixel_size"], np.integer)
                assert read(g.rlnTomoTiltSeriesStarFile[0])[cols[-2:]].values[0].tolist() == target
        aln = original
        print("All routes: NumPy", version("numpy"), "int8 scaled to", expected, "float64 to [168, 148]")
        inputs(["T01"], filename="in/token.star")
        unsafe = read("in/001.star")
        unsafe.loc[1, "rlnMicrographName"] = "_1.mrc"
        mrcfile.write("_1.mrc", images[1])
        starfile.write({"T01": unsafe}, "in/T01.star")
        for mode in routes:
            path = read(run(mode, mode+"token", source="in/token.star")).rlnTomoTiltSeriesStarFile[0]
            assert "\n_1.mrc\t" in Path(path).read_text()
            try:
                read(path)
            except ValueError as err:
                assert "Length mismatch" in str(err)
            else:
                raise AssertionError("unexpected STAR round trip")
        unsafe.loc[1, "rlnMicrographName"] = "data_1.mrc"
        starfile.write({"T01": unsafe.iloc[[1, 2, 0]]}, "reserved.star")
        try:
            read("reserved.star")
        except TypeError as err:
            assert "unpack" in str(err)
        else:
            raise AssertionError("unexpected data_ round trip")
        print("First-field _1.mrc and data_1.mrc failed STAR round trips")
        run("A", "gpu", "--gpu", "0", "--gpu", "3", "--do-tilt-angle-offset-correction", control=False)
        assert calls[0][1]["gpu_ids"] == [0,3] and calls[0][1]["correct_tilt_angle_offset"] is True
        offset = None
        run("P", "nooffset")
        assert read("nooffset/tilt_series/001.star").rlnTomoYTilt.tolist() == [-23.5,5.5,31.5]
        run("A", "unknown", "--tomogram-name", "missing", error="KeyError")
        assert not calls
        old = read("in/001.star")
        for axis, row in zip("XYZW", np.eye(4, dtype=int)):
            old["rlnTomoProj"+axis] = "[" + ",".join(map(str, row)) + "]"
        old["rlnTomoYTilt"] = 99
        starfile.write({"001": old}, "in/001.star", overwrite=True)
        run("A", "legacy")
        mixed = read("legacy/tilt_series/001.star")
        assert mixed.rlnTomoYTilt[0] == -25
        assert all(mixed[k].equals(old[k]) for k in old if k.startswith("rlnTomoProj"))
        fail.add("001")
        assert "001" not in run("A", "zero").read_text() and len(calls) == 1
        inputs(["001", "B"])
        Path("part/external/001").mkdir(parents=True)
        Path("part/external/001/001.edf").touch()
        g = read(run("F", "part"))
        assert [k["basename"] for _, k in calls] == ["001", "B"] and g.rlnTomoName.tolist() == ["B"]
        assert g.rlnEtomoDirectiveFile[0] == "part/external/B/B.edf" and not Path(g.rlnEtomoDirectiveFile[0]).exists()
        fail.clear()
        aln = aln.iloc[:2]
        assert not run("A", "short", error="ValueError").exists()
        Path("2.mrc").rename("missing.mrc")
        assert not run("P", "missing", error="FileNotFoundError").exists() and not calls
    print("Synthetic CLI, I/O, association, conversions, skip and failure checks passed")


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--probe"]):
        raise SystemExit("Run without optimization: python check_relion_alignment.py [--probe]")
    entry = check()
    if "--probe" in sys.argv:
        probe(entry)
