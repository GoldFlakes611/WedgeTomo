"""RELION preparation decisions on linked, motion-corrected observations."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import mrcfile
from pydantic import Field, JsonValue

from . import (
    pixelio,
    relion_ctf,
    relion_etomo,
    relion_movie,
    relion_options,
    relion_star,
    sta_files,
    sta_io,
    sta_jobs,
    sta_movies,
    sta_native,
    storage,
)
from .capacity import MIB
from .geometry import require
from .measured import Name, Positive, Record, Size
from .recipes import AnalysisRequest, Recipe
from .sta_movies import State


def references(state: State) -> tuple[str, str]:
    """The manager writes the global table and one local file in the same job."""
    paths = [
        n
        for n, ref in state.tree.files.items()
        if ref.kind == "table"
        and Path(n).parts[0] == Path(state.table).parts[0]
        and n != state.table
        and Path(n).stem == state.series
    ]
    require(len(paths) == 1, f"expected one linked table for {state.series}")
    return state.table, paths[0]


def _base(work: sta_files.Work, state: State, images: set[str]) -> None:
    names = references(state)
    work.bind(state.tree, [*names, *sorted(images)], copies=names)
    # Retain links to unmodified ancestors. Their images are neither
    # duplicated nor required to be online for a metadata-only operation.
    work.files.update(state.tree.files)


def movie(row: dict[str, str], state: State) -> str:
    stem = Path(row["MicrographName"]).stem
    matches = [
        e.name
        for e in state.acquisition.exposures
        if Path(e.name).stem.replace(".", "_") == stem
    ]
    require(len(matches) == 1, f"missing or ambiguous original view for {stem}")
    return matches[0]


def check_views(views: list[dict[str, str]], state: State) -> None:
    source = state.acquisition.by_movie()
    selected = source.keys() - state.excluded.keys()
    require(
        len(views) == len(selected) and {movie(r, state) for r in views} == selected,
        "RELION omitted or repeated a view",
    )
    for row in views:
        e = source[movie(row, state)]
        relion_movie.check(
            row,
            TomoNominalStageTiltAngle=e.angle_deg,
            MicrographPreExposure=e.prior_e_A2,
        )
        state.tree.need(row["MicrographName"], "view")


def update(
    state: State,
    work: sta_files.Work,
    table: str,
    history: str,
    following: str | tuple[str, ...],
    settings: Record,
    **changes: object,
) -> State:
    data = state.model_dump()
    data.update(
        tree=work.tree,
        table=table,
        history=(*state.history, history),
        next_operations=(following,) if isinstance(following, str) else following,
        parameters=settings.model_dump(mode="json"),
        **changes,
    )
    return State.model_validate(data)


class Ctf(Record):
    use_given_ps: bool = True
    Box: Size = 512
    ResMin: Positive = Field(default=50.0, le=50.0)
    ResMax: Positive = 5.0
    dFMin: Positive = 5000.0
    dFMax: Positive = 50000.0
    FStep: Positive = 500.0
    dAst: float = Field(default=100.0, ge=0)
    localsearch_nominal_defocus: float = Field(default=10000.0, ge=0)
    exp_factor_dose: float = Field(default=100.0, ge=0)
    fast_search: bool = True


def _ctf(root: Path, state: State, spec: Ctf) -> sta_jobs.Step:
    pitch = state.parameters.get("spectrum_A") if spec.use_given_ps else state.pitch_A
    if not isinstance(pitch, float):
        raise ValueError(
            "need summed spectra with known sampling or select the real-space views"
        )
    require(
        spec.ResMax >= 2 * pitch and spec.ResMax < spec.ResMin,
        "CTF search is outside the Nyquist band or has reversed bounds",
    )
    kind = "power" if spec.use_given_ps else "view"
    photos = {k for k, ref in state.tree.files.items() if ref.kind == kind}
    acq = state.acquisition
    require(
        len(photos) == len(acq.exposures),
        f"need one {kind} per exposure, check the motion settings",
    )
    if spec.use_given_ps:
        width = state.parameters.get("ps_size") or 512
        require(spec.Box == width, "spectrum window and CTF box disagree")
    if spec.localsearch_nominal_defocus:
        require(
            all(e.defocus_um and e.defocus_um < 0 for e in acq.exposures),
            "nominal search requires a negative defocus for every view",
        )
    cmd = relion_movie.command(
        relion_options.CTF,
        i=state.table,
        o="Ctf/",
        is_ctffind4=True,
        ctffind_exe="ctffind",
        **spec.model_dump(mode="json"),
    )
    launch = sta_native.relion(cmd, delegates=("ctffind", "gs"))
    table = "Ctf/tilt_series_ctf.star"

    def run(work: sta_files.Work) -> State:
        _base(work, state, photos)
        log = launch.run(work)
        require(
            "Using CTFFIND executable in: ctffind" in log,
            "missing CTFFIND worker evidence",
        )
        row, name, views = sta_movies.tables(work.path, table, state.series)
        relion_movie.check(row, TomoTiltSeriesPixelSize=state.pitch_A)
        check_views(views, state)
        quality = {k: v.copy() for k, v in state.quality.items()}
        for v in views:
            key = movie(v, state)
            source = v["CtfPowerSpectrum" if spec.use_given_ps else "MicrographName"]
            require(source in photos, "wrong CTF fit source")
            ctf = sta_files.relative(v["CtfImage"].removesuffix(":mrc"))
            stem = ctf.removesuffix(".ctf")
            script = relion_movie.text(work.path, stem + "_ctffind4.com")
            commands = script.splitlines()
            require(
                len(commands) > 10 and commands[3] == ctf, "unexpected CTFFIND dialogue"
            )
            path = commands[2]
            require(
                (work.path / path).resolve() == (work.path / source).resolve(),
                "CTF power spectrum association changed",
            )
            for actual, expected in zip(
                commands[4:9],
                (
                    pitch,
                    acq.calibration.voltage_kV,
                    acq.calibration.spherical_aberration_mm,
                    acq.calibration.amplitude_contrast,
                    spec.Box,
                ),
                strict=True,
            ):
                require(
                    relion_movie.within(float(actual), expected),
                    "unrequested CTFFIND sampling or microscope setting",
                )
            fit = relion_ctf._fit(
                relion_movie.text(work.path, stem + ".txt"), path, False
            )
            relion_movie.check(
                v,
                DefocusU=fit.u_A,
                DefocusV=fit.v_A,
                DefocusAngle=relion_ctf.star_value(fit.azimuth_deg),
                CtfFigureOfMerit=relion_ctf.star_value(fit.correlation),
            )
            quality[key].update(
                fit=fit.model_dump(mode="json"),
                search_low_A=float(commands[9]),
                search_high_A=float(commands[10]),
                min_defocus_A=float(commands[11]),
                max_defocus_A=float(commands[12]),
            )
            work.collect(ctf, "ctf")
            for suffix in (".txt", "_avrot.txt", "_ctffind4.com", "_ctffind4.log"):
                work.collect(stem + suffix, "diagnostic")
        for keep in (table, name):
            work.collect(keep, "table")
        for optional in ("Ctf/power_spectra_fits.star", "Ctf/logfile.pdf"):
            if (work.path / optional).is_file():
                work.collect(optional, "diagnostic")
        return update(
            state, work, table, "ctf-estimate", "tilt-selection", spec, quality=quality
        )

    return sta_native.step(
        {
            "views": len(photos),
            "source": kind,
            "source_pitch_A": pitch,
            "applied": list(state.history),
            "effective": spec.model_dump(mode="json"),
            "next": ["tilt-selection"],
            "blocked": state.tree.preview(root, [*references(state), *photos]),
        },
        [launch],
        run,
        retained=len(photos) * (5 * MIB + 4 * spec.Box**2),
        scratch=300 * MIB,
        memory=768 * MIB,
    )


class Review(Record):
    reason: Name
    excluded: dict[Name, Name]


def _select(root: Path, state: State, spec: Review) -> sta_jobs.Step:
    remaining = state.acquisition.by_movie().keys() - spec.excluded.keys()
    flat = sorted(n for n in remaining if state.quality[n].get("exclusion_required"))
    require(
        not flat,
        f"exclude tilts with empty motion products before alignment: {', '.join(flat)}",
    )
    require(
        len(remaining) >= 3 and spec.excluded.keys() <= state.quality.keys(),
        "choose three or more included tilts and name only original movies",
    )
    table = "Review/selected_tilt_series.star"
    local = f"Review/tilt_series/{state.series}.star"

    def run(work: sta_files.Work) -> State:
        _base(work, state, set())
        global_row, _, original = sta_movies.tables(
            work.path, state.table, state.series
        )
        check_views(original, state)
        rows = [r for r in original if movie(r, state) in remaining]
        require(
            len({v["TomoNominalStageTiltAngle"] for v in rows}) == len(rows),
            "alignment needs unique nominal tilts",
        )
        global_row["TomoTiltSeriesStarFile"] = local
        (work.path / local).parent.mkdir(parents=True)
        (work.path / local).write_bytes(relion_star.encode(state.series, rows))
        (work.path / table).write_bytes(relion_star.encode("global", [global_row]))
        _, _, written = sta_movies.tables(work.path, table, state.series)
        require(written == rows, "exclusion changed retained views")
        work.collect(local, "table")
        work.collect(table, "table")
        return update(
            state,
            work,
            table,
            "selection",
            ("relion-align", "relion-sample"),
            spec,
            excluded=spec.excluded,
        )

    return sta_native.step(
        {
            "selected": len(remaining),
            "excluded": spec.excluded,
            "reason": spec.reason,
            "views": [
                {**e.model_dump(mode="json"), **state.quality[e.name]}
                for e in state.acquisition.exposures
            ],
            "blocked": state.tree.preview(root, references(state)),
            "next": ["relion-align", "relion-sample"],
        },
        [],
        run,
        retained=4 * MIB,
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    state = sta_movies.parent(root, c, req)
    raw = storage.encode(req.settings)
    if req.operation == "relion-ctf":
        return _ctf(root, state, Ctf.model_validate_json(raw))
    if req.operation == "tilt-selection":
        return _select(root, state, Review.model_validate_json(raw))
    if req.operation == "relion-sample":
        from . import sta_sampling

        return sta_sampling.prepare(
            root, state, sta_sampling.Sampling.model_validate_json(raw)
        )
    if req.operation == "relion-align":
        return _align(root, state, Fiducials.model_validate_json(raw))
    if req.operation == "relion-reconstruct":
        return _reconstruct(root, state, Reconstruction.model_validate_json(raw))
    raise ValueError("unknown series operation")


class Fiducials(Record):
    """RELION's IMOD fiducial mode only forwards the gold diameter.

    The tomogram thickness option is consumed in other alignment modes.
    """

    diameter_nm: Positive
    prealignment_bin: Literal[2, 4, 8] = 8


def _stack_fiducials(
    root: Path,
    base: Path,
    series: str,
    rows: list[dict[str, str]],
    shape: tuple[int, int],
    pitch: float,
    axis: float,
    spec: Fiducials,
    check: Callable[[], None],
) -> dict[str, str]:
    """Stream RELION's tilt-sorted stack into the private batchruntomo folder.

    The C++ manager's full-field stack is a double-precision allocation
    followed by a float32 write. The input images are already float32.
    Write a single plane at a time with identical samples, then let the
    manager join the completed IMOD solution with --only_do_unfinished.
    """
    views = sorted(rows, key=lambda r: float(r["TomoNominalStageTiltAngle"]))
    names = [sta_files.relative(r["MicrographName"]) for r in views]
    angles = [float(r["TomoNominalStageTiltAngle"]) for r in views]
    require(len(set(names)) == len(set(angles)) == len(views), "ambiguous tilt stack")
    base.mkdir(parents=True)
    directive = relion_etomo.TEMPLATE.replace(
        b"newstack.BinByFactor = 2",
        f"newstack.BinByFactor = {spec.prealignment_bin}".encode(),
    )
    directive += (
        f"setupset.copyarg.rotation = {axis:.9g}\n"
        f"setupset.copyarg.pixel = {pitch / 10:.9g}\n"
        f"setupset.copyarg.gold = {spec.diameter_nm:.9g}\n"
    ).encode()
    (base / "batchDirective.adoc").write_bytes(directive)
    (base / (series + ".rawtlt")).write_text("".join(f"{v:.6g}\n" for v in angles))

    def planes() -> Iterator[pixelio.Plane]:
        for name in names:
            check()
            with (
                sta_io.plane_read(root / name, check),
                mrcfile.mmap(root / name, mode="r") as f,
            ):
                require(
                    int(f.header.mode) == 2
                    and relion_movie.within(float(f.voxel_size.x), pitch)
                    and relion_movie.within(float(f.voxel_size.y), pitch),
                    "invalid aligned input precision or sampling",
                )
                yield f.data

    hashes = pixelio.write_stack(
        base / (series + ".mrc"), shape, len(views), pitch, planes()
    )
    return dict(zip(names, hashes, strict=True))


def _projection(
    row: dict[str, str],
    coeffs: str,
    raw: float,
    fitted: float,
    offset: float,
    pitch: float,
    shape: tuple[int, int],
) -> float:
    import math

    from .measured import Transform

    a, b, c, d, tx, ty = map(float, coeffs.split())
    xf = Transform(matrix=(a, b, c, d), shift_px=(tx, ty))
    require(
        abs(raw - float(row["TomoNominalStageTiltAngle"])) <= 0.011,
        "alignment reordered projection identity",
    )
    require(
        abs(float(row["TomoYTilt"]) - (fitted - offset)) <= 1e-4
        and float(row.get("TomoXTilt", "0")) == 0.0,
        "unexpected aligned inclination or offset",
    )
    phi = math.radians(float(row["TomoZRot"]))
    dx, dy = (
        float(row["TomoXShiftAngst"]) / pitch,
        float(row["TomoYShiftAngst"]) / pitch,
    )
    radius = 0.0
    for i in (-1, 1):
        for j in (-1, 1):
            x, y = i * (shape[0] - 1) / 2, j * (shape[1] - 1) / 2
            actual = (
                x * math.cos(phi) - y * math.sin(phi) + dx,
                x * math.sin(phi) + y * math.cos(phi) + dy,
            )
            radius = max(radius, math.dist(actual, xf.inverse(x, y)))
    return radius


def _align(root: Path, state: State, spec: Fiducials) -> sta_jobs.Step:
    import os
    import re

    from . import science as s
    from . import sta_sampling
    from . import warp_etomo_env as etomo

    directory = sta_native.variable("WEDGE_STA_IMOD")
    runtime = etomo.discover({**os.environ, "WEDGE_ETOMO_IMOD": directory})
    etomo._required(runtime)
    native = sta_native.manager(
        relion_options.ALIGN,
        dict(
            i=state.table,
            o="Align/",
            imod_fiducials=True,
            fiducial_diameter=spec.diameter_nm,
            batchtomo_exe="batchruntomo",
            only_do_unfinished=True,
        ),
    )
    launch = sta_native.relion(native, delegates=("gs", "alignlog"))
    batch = Path(directory) / "bin/batchruntomo"
    from .relion_profiles import DATA

    require(
        storage.digest(batch) == DATA["batchruntomo"][1], "changed IMOD batch worker"
    )
    extra = (
        s.Build(name="batchruntomo", version="5.1.12", sha256=storage.digest(batch)),
        s.Build(
            name="Etomo",
            version="5.1.12",
            sha256=storage.digest(Path(directory) / "bin/etomo.jar"),
        ),
    )
    images = sta_sampling.names(state, ".mrc")
    shape = sta_sampling.shape(state)
    table = "Align/aligned_tilt_series.star"
    folder = "Align/external/" + state.series + "/"
    args = (
        "-DirectiveFile",
        folder + "batchDirective.adoc",
        "-CurrentLocation",
        folder,
        "-RootName",
        state.series,
        "-EndingStep",
        "6",
    )
    direct = sta_native.Call(
        s.Command(program="batchruntomo", arguments=args),
        [str(batch), *args],
        launch.env,
        extra,
    )

    def run(work: sta_files.Work) -> State:
        _base(work, state, images)
        env = etomo.environment(work.path / "etomo", runtime)
        for variable in ("LD_LIBRARY_PATH", "PATH"):
            env[variable] = env[variable] + os.pathsep + launch.env[variable]
        base = work.path / folder
        _, _, inputs = sta_movies.tables(work.path, state.table, state.series)
        check_views(inputs, state)
        hashes = _stack_fiducials(
            work.path,
            base,
            state.series,
            inputs,
            (shape[0], shape[1]),
            state.pitch_A,
            state.acquisition.calibration.axis_deg,
            spec,
            work.ctx.check,
        )
        native_env = {**launch.env, **env}
        log = work.command(native_env)
        (base / "log.txt").write_text(log)
        if not (
            "Completed dataset " + state.series + " through step 6" in log
            and "Batch run finished; no failures occurred" in log
            and "ABORT SET:" not in log
        ):
            # Preserve native failure diagnostics before the private tree is released.
            for filename in (
                "align.log",
                "track.log",
                "autofidseed.log",
                "prenewst.log",
            ):
                path = base / filename
                if path.is_file():
                    work.ctx.append(path.read_bytes()[-2000:])
            raise ValueError("IMOD batch stopped before alignment, see the attempt log")
        require(
            all(
                (base / (state.series + ext)).is_file()
                for ext in (".xf", ".tlt", ".edf")
            ),
            "missing IMOD solution for RELION continuation",
        )
        joined = work.command(native_env)
        require(
            "skipping all tomograms" in joined and "  * " + state.series not in joined,
            "RELION did not reuse the IMOD solution",
        )
        report = (base / "align.log").read_text(errors="replace")
        metrics = re.findall(
            r"Residual error mean and sd:\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", report
        )
        require(metrics, "missing IMOD alignment fit")
        offsets = re.findall(r"AngleOffset\s*=\s*([0-9.eE+-]+)", report)
        offset = float(offsets[-1]) if offsets else 0.0
        row, name, views = sta_movies.tables(work.path, table, state.series)
        relion_movie.check(row, TomoTiltSeriesPixelSize=state.pitch_A)
        check_views(views, state)
        quality = {k: v.copy() for k, v in state.quality.items()}

        def column(extension: str) -> list[str]:
            return (base / (state.series + "." + extension)).read_text().splitlines()

        worst = 0.0
        for v, xf, raw, tlt in zip(
            views, column("xf"), column("rawtlt"), column("tlt"), strict=True
        ):
            deviation = _projection(
                v,
                xf,
                float(raw),
                float(tlt),
                offset,
                state.pitch_A,
                (shape[0], shape[1]),
            )
            worst = max(worst, deviation)
            if deviation > 0.001:
                work.ctx.append(
                    (
                        f"{v['MicrographName']} XF {xf} and RELION "
                        f"({v['TomoZRot']} deg, {v['TomoXShiftAngst']}, {v['TomoYShiftAngst']} A)"
                        f" differ by {deviation} detector px\n"
                    ).encode()
                )
            quality[movie(v, state)].update(
                aligned_input_sha256=hashes[v["MicrographName"]],
                xf=xf,
                tilt_deg=float(tlt),
                angle_offset_deg=offset,
                star_field_error_px=deviation,
                mean_residual_nm=float(metrics[-1][0]),
                sd_residual_nm=float(metrics[-1][1]),
            )
        require(
            worst <= 0.001,
            f"IMOD field and STAR differ by {worst} px, inspect the alignment log",
        )
        for field in (table, name):
            work.collect(field, "table")
        for name in (
            "batchDirective.adoc",
            "log.txt",
            "align.log",
            state.series + ".xf",
            state.series + ".tlt",
            state.series + ".rawtlt",
            state.series + ".edf",
        ):
            work.collect(
                folder + name,
                "aligned" if name.endswith((".xf", ".tlt")) else "diagnostic",
            )
        for file in sorted(base.iterdir()):
            if storage.regular(file) and file.suffix in (
                ".log",
                ".com",
                ".fid",
                ".resid",
                ".xtilt",
                ".mod",
            ):
                work.collect(folder + file.name, "diagnostic")
        return update(
            state, work, table, "alignment", "relion-reconstruct", spec, quality=quality
        )

    return sta_native.step(
        {
            "accepted": len(images),
            "stack_mode": "stream-float32",
            "prealignment_bin": spec.prealignment_bin,
            "diameter_nm": spec.diameter_nm,
            "axis_deg": state.acquisition.calibration.axis_deg,
            "blocked": state.tree.preview(root, [*references(state), *images]),
            "applied": list(state.history),
            "next": ["relion-reconstruct"],
        },
        [direct, launch],
        run,
        retained=128 * MIB,
        scratch=8 * 1024 * MIB,
        memory=4 * 1024 * MIB,
    )


class Reconstruction(Record):
    width: Size
    height: Size
    depth: Size
    pitch_A: Positive
    parameters: dict[Name, JsonValue] = {}

    def shape(self, pitch: float) -> tuple[int, int, int]:
        scale = self.pitch_A / pitch
        require(scale >= 1, "use the recorded tilt sampling or coarser")
        return (
            int(self.width / scale + 0.5),
            int(self.height / scale + 0.5),
            int(self.depth / scale),
        )


def _reconstruct(root: Path, state: State, spec: Reconstruction) -> sta_jobs.Step:
    import math

    from . import science as s
    from . import sta_assets, sta_sampling
    from .particles import Frame

    shape = spec.shape(state.pitch_A)
    require(min(shape) > 1, "empty reconstructed grid")
    target = "Reconstruct"
    settings = spec.parameters
    require(
        settings.keys()
        <= {
            "no_weight",
            "pre_weight",
            "keep_mean",
            "SNR",
            "Fc",
            "ctf",
            "skip_wiener",
            "td",
            "tf",
            "bfactor_per_edose",
        },
        "choose supported real-space options and an explicit pitch",
    )
    cmd = sta_native.manager(
        relion_options.RECON,
        dict(
            t=state.table,
            o=target + "/",
            w=spec.width,
            h=spec.height,
            d=spec.depth,
            binned_angpix=spec.pitch_A,
            generate_split_tomograms=True,
            j=1,
            **settings,
        ),
    )
    launch = sta_native.relion(cmd)
    names = references(state)
    included = set(state.acquisition.by_movie()) - state.excluded.keys()
    images = sta_sampling.names(state, "_EVN.mrc", "_ODD.mrc")
    grid = (spec.width, spec.height, spec.depth)
    table = target + "/tomograms.star"
    volume_bytes = math.prod(shape) * 4
    views_bytes = sum(state.tree.need(n).size for n in images) // 2

    def run(work: sta_files.Work) -> State:
        _base(work, state, images)
        log = launch.run(work)
        require(table in log, "missing native reconstruction table")
        row, name, rows = sta_movies.tables(work.path, table, state.series)
        check_views(rows, state)
        relion_movie.check(
            row,
            TomoSizeX=grid[0],
            TomoSizeY=grid[1],
            TomoSizeZ=grid[2],
            TomoTiltSeriesPixelSize=state.pitch_A,
            TomoTomogramBinning=spec.pitch_A / state.pitch_A,
        )
        work.collect(table, "table")
        work.collect(name, "table")
        assets = {}
        for k, label in enumerate(("even", "odd"), 1):
            filename = sta_files.relative(row["TomoReconstructedTomogramHalf" + str(k)])
            reg = sta_assets.Registration(
                role="half",
                source=state.table,
                frame=state.series,
                hand="positive",
                origin="centered",
                half_group=work.revision,
                half=1 if k == 1 else 2,
                evidence=f"RELION split tomogram from {label} movie frames. XYZ axes, tilt defocus hand is recorded separately",
            )
            header = sta_assets.inspect(work.path / filename, reg)
            require(
                header.dimensions_xyz == shape
                and header.sampling_A
                and all(
                    math.isclose(v, spec.pitch_A, rel_tol=1e-5)
                    for v in header.sampling_A
                ),
                f"unexpected {label} reconstructed geometry",
            )
            ref = work.collect(filename, "half")
            assets[filename] = sta_assets.describe(
                work.revision,
                filename,
                sta_files.Tree(files={filename: ref}),
                reg,
                header,
                cmd.program,
            )
        sta_assets.compatible(*tuple(assets.values()), halves=True)
        frame = Frame.relion(
            state.series,
            work.revision,
            state.series,
            grid,
            state.pitch_A,
            evidence="RELION tomogram set and projection matrices, origin N/2",
        )
        return update(
            state,
            work,
            table,
            "reconstruction",
            "denoise-train",
            spec,
            maps={k: v.model_dump(mode="json") for k, v in assets.items()},
            frame=frame,
        )

    return sta_native.step(
        {
            "grid_xyz": list(shape),
            "output_pitch_A": spec.pitch_A,
            "accepted": len(included),
            "applied": list(state.history),
            "next": ["denoise-train"],
            "blocked": state.tree.preview(root, [*names, *images]),
        },
        [launch],
        run,
        retained=2 * volume_bytes + 8 * MIB,
        scratch=256 * MIB,
        memory=max(3 * views_bytes, views_bytes + 7 * volume_bytes) + 512 * MIB,
        effective=(
            s.Setting(name="pitch", value=spec.pitch_A, unit="A/px"),
            s.Setting(name="observation_halves", value=("even", "odd")),
        ),
    )
