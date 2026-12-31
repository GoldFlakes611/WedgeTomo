"""Bounded native cryoCARE training and RELION prediction for annotation."""

from __future__ import annotations

import json
import math
import os
import tarfile
from dataclasses import replace
from pathlib import Path

from pydantic import Field

from . import science as s
from . import (
    sta_activity,
    sta_assets,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_movies,
    sta_native,
    sta_preparation,
    storage,
)
from .capacity import MIB
from .geometry import require
from .measured import Positive, Record, Size
from .recipes import AnalysisRequest, Recipe
from .sta_movies import State

BODIES = {
    "cryoCARE_extract_train_data.py": "f2120c13418acf0f80eae902a7925d220e7157bc1c78e5be9245cb853b5e082a",
    "cryoCARE_predict.py": "f2fdc7179f53543e77fa4ff46ab463e6797313efeafc5036c575e8b15b76ff00",
    "cryoCARE_train.py": "4e1d639483da7a2753c31db0bc616150a551dc025153a104fb4ada7a149eb7bb",
}

BASE = "Train"
DATA = BASE + "/external/training"
MODEL = BASE + "/denoising_model.tar.gz"
EXTRACT = "cryoCARE_extract_train_data.py"
TRAIN = "cryoCARE_train.py"
PREDICT = "cryoCARE_predict.py"
CARE = "cryoCARE 0.3.0, TensorFlow 2.7"
PYTHON_HASH = "84c920f304e265c53096e42d83309c6f7b829988f937a7dd15c24eebcb63f59a"


class Train(Record):
    number_training_subvolumes: int = Field(ge=20)
    subvolume_sidelength: int = Field(ge=64)
    epochs: Size
    steps_per_epoch: Size
    batch_size: Size
    depth: int = Field(default=3, ge=1, le=4)
    first_filters: Size = 16
    learning_rate: Positive = 0.0004
    devices: sta_devices.Request


class Predict(Record):
    tiles_zyx: tuple[Size, Size, Size]
    devices: sta_devices.Request


def halves(state: State) -> tuple[sta_assets.Asset, sta_assets.Asset]:
    found = [
        sta_assets.Asset.model_validate_json(storage.encode(v))
        for v in state.maps.values()
    ]
    pair = sorted(
        (a for a in found if a.registration.role == "half"),
        key=lambda a: a.registration.half or 0,
    )
    require(
        len(pair) == 2
        and state.frame
        and pair[0].registration.half_group == state.frame.reconstruction,
        "require two registered frame halves from this reconstruction",
    )
    x, y = pair
    sta_assets.compatible(x, y, halves=True)
    require(x.file.sha256 != y.file.sha256, "identical training halves")
    return x, y


def _runtime(name: str) -> tuple[Path, s.Build, s.Build, dict[str, str]]:
    base = Path(sta_native.variable("WEDGE_STA_CRYOCARE"))
    python = base / "bin/python"
    script = base / "bin" / name
    require(
        base.is_absolute()
        and script.is_file()
        and python.is_file()
        and storage.digest(python) == PYTHON_HASH,
        f"missing pinned cryoCARE environment for {name}",
    )
    # Pip installs a location-specific shebang. Validate the script body separately.
    _, sep, source = script.read_bytes().partition(b"\n")
    from hashlib import sha256

    require(
        sep and sha256(source).hexdigest() == BODIES[name],
        f"unqualified cryoCARE entry point {name}",
    )
    packages = base / "lib/python3.9/site-packages/nvidia"
    libs = sorted(packages.glob("*/lib"))
    require(libs, "missing CUDA libraries for cryoCARE")
    env = dict(
        LD_LIBRARY_PATH=os.pathsep.join(map(str, [*libs, "/usr/lib/wsl/lib"])),
        MPLBACKEND="Agg",
        TF_NUM_INTRAOP_THREADS="1",
        TF_NUM_INTEROP_THREADS="1",
        TF_FORCE_GPU_ALLOW_GROWTH="true",
        TF_CPP_MIN_LOG_LEVEL="1",
        PYTHONUNBUFFERED="1",
        TF_DATA_AUTOTUNE_MAX_PARALLELISM="1",
    )
    return (
        script,
        s.Build(name=name, version=CARE, sha256=storage.digest(script)),
        s.Build(name="cryoCARE-python", version="3.9.25", sha256=PYTHON_HASH),
        env,
    )


def _delegate(
    name: str, filename: str, binding: sta_devices.Binding | None
) -> sta_native.Call:
    script, build, interpreter, libs = _runtime(name)
    python = script.parent / "python"
    cmd = s.Command(program=name, arguments=("--conf", filename))
    env = {**sta_native.environment(), **libs}
    route = None
    if binding:
        env["CUDA_VISIBLE_DEVICES"] = binding.visible
        route = sta_activity.Route(binding, (sta_activity.target(name, python),))
    return sta_native.Call(
        cmd,
        [str(python), str(script), *cmd.arguments],
        env,
        (build, interpreter),
        acceleration=route,
    )


def settings(
    spec: Train, even: str, odd: str, binding: sta_devices.Binding
) -> tuple[storage.Record, storage.Record]:
    # Pinned tomography_python_programs/denoise/cryoCARE/_utils.py. The
    # wrapper fixes batch size at 16. Invoke the same two workers directly
    # so that memory demand and training time are explicit recipe fields.
    side = spec.subvolume_sidelength
    extraction = dict(
        even=[even],
        odd=[odd],
        patch_shape=[side] * 3,
        num_slices=spec.number_training_subvolumes,
        split=0.9,
        tilt_axis="Y",
        n_normalization_samples=round(spec.number_training_subvolumes * 0.1),
        path=DATA,
        overwrite=True,
    )
    train = dict(
        train_data=DATA,
        epochs=spec.epochs,
        steps_per_epoch=spec.steps_per_epoch,
        batch_size=spec.batch_size,
        unet_kern_size=3,
        unet_n_depth=spec.depth,
        unet_n_first=spec.first_filters,
        learning_rate=spec.learning_rate,
        model_name="denoising_model",
        path=BASE,
        overwrite=True,
        gpu_id=binding.devices,
    )
    return extraction, train


def _train(root: Path, state: State, spec: Train) -> sta_jobs.Step:
    even, odd = halves(state)
    shape = even.header.dimensions_xyz
    side = spec.subvolume_sidelength
    require(
        min(shape) > 2 * side and side % 2**spec.depth == 0,
        "training patches must fit both partitions and divide by U-Net stride",
    )
    binding = sta_devices.resolve(spec.devices, sta_devices.inventory())
    require(
        spec.batch_size % len(binding.boards) == 0,
        "split an integral training batch across all GPUs",
    )
    patch_memory = (
        4 * side**3 * spec.first_filters * spec.batch_size // len(binding.boards)
    )
    require(
        40 * patch_memory <= spec.devices.vram_mib * MIB,
        "estimated training activations exceed requested VRAM, reduce batch or patch",
    )
    extract, train = settings(spec, even.name, odd.name, binding)
    configs = {
        DATA + "/train_data_config.json": extract,
        DATA + "/train_config.json": train,
    }
    a, b = configs
    calls = [_delegate(EXTRACT, a, None), _delegate(TRAIN, b, binding)]
    names = [even.name, odd.name]

    def run(work: sta_files.Work) -> State:
        sta_preparation._base(work, state, set(names))
        (work.path / DATA).mkdir(parents=True)
        for filename, config in configs.items():
            (work.path / filename).write_text(storage.encode(config) + "\n")
        calls[0].run(work)
        for subset in ("train", "val"):
            require(
                (work.path / DATA / (subset + "_data.npz")).stat().st_size > 0,
                "empty cryoCARE patch manifest",
            )
        log = calls[1].run(work)
        _gpu_log(log, binding)
        require(
            "val_loss" in log and "nan" not in log.lower().split("loss: ")[-1][:4],
            "no finite training validation loss",
        )
        with tarfile.open(work.path / MODEL, "r:gz") as archive:
            files = {Path(t.name).name for t in archive if t.isfile() and t.size > 0}
        require(
            {"config.json", "history.dat", "norm.json"} <= files
            and any(n.endswith(".h5") for n in files),
            "incomplete cryoCARE model archive",
        )
        norm = json.loads((work.path / BASE / "denoising_model/norm.json").read_text())
        require(
            math.isfinite(norm["mean"]) and 0 < norm["std"] < math.inf,
            "invalid training normalization",
        )
        work.collect(MODEL, "model")
        for cfg in configs:
            work.collect(cfg, "metadata")
        for name in ("history.dat", "norm.json", "config.json"):
            work.collect(BASE + "/denoising_model/" + name, "diagnostic")
        return sta_preparation.update(
            state, work, state.table, "denoise-training", "denoise-predict", spec
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, names),
            extract=extract,
            train=train,
            source_halves=names,
            route="RELION configuration with explicit native cryoCARE training batch",
            next=["denoise-predict"],
        ),
        calls,
        run,
        retained=96 * MIB,
        scratch=512 * MIB,
        memory=2 * even.file.size + 2304 * MIB + 8 * patch_memory,
    )


def _gpu_log(log: str, binding: sta_devices.Binding) -> None:
    require(
        all(f"GPU {i} successfully found" in log for i in binding.devices)
        and "No GPUs found" not in log,
        "cryoCARE could not confirm each requested GPU",
    )


def _predict(root: Path, state: State, spec: Predict) -> sta_jobs.Step:
    even, odd = halves(state)
    state.tree.need(MODEL, "model")
    binding = sta_devices.resolve(spec.devices, sta_devices.inventory())
    require(
        len(binding.boards) == 1,
        "cryoCARE 0.3 prediction uses one GPU, select one worker",
    )
    depth = state.parameters.get("depth")
    if not isinstance(depth, int):
        raise ValueError("missing training stride for this model")
    block = 2**depth
    sizes = tuple(n + n % block for n in reversed(even.header.dimensions_xyz))
    require(
        all(
            n % block == 0 and count <= n // block
            for n, count in zip(sizes, spec.tiles_zyx, strict=True)
        ),
        "incompatible cryoCARE padding or tile count, use a compatible training depth and grid",
    )
    folder = "Predict"
    from . import sta_options

    cmd = sta_native.native_arguments(
        sta_options.Options(
            tool="denoise_predict",
            values={
                "cryocare-path": "CryoCARE",
                "tomogram-star-file": state.table,
                "model-file": MODEL,
                "output-directory": folder,
                "tomogram-name": state.series,
                "n-tiles": list(spec.tiles_zyx),
                "gpu": list(binding.devices),
            },
        )
    )
    script, build, interpreter, libs = _runtime(PREDICT)
    python = script.parent / "python"
    require(
        script.read_bytes().splitlines()[0] == b"#!" + os.fsencode(python),
        "reinstall cryoCARE in the selected environment",
    )
    call = sta_native.relion(
        cmd, overrides={**libs, "CUDA_VISIBLE_DEVICES": binding.visible}
    )
    route = sta_activity.Route(binding, (sta_activity.target(PREDICT, python),))
    launch = replace(
        call, builds=(*call.builds, build, interpreter), acceleration=route
    )
    names = {MODEL, even.name, odd.name}
    table = folder + "/tomograms.star"

    def run(work: sta_files.Work) -> State:
        sta_preparation._base(work, state, names)
        work.stage("CryoCARE/" + PREDICT, script)
        log = launch.run(work)
        _gpu_log(log, binding)
        require(
            "Denoised tomograms successfully generated" in log,
            "missing denoising completion",
        )
        global_row, local, views = sta_movies.tables(work.path, table, state.series)
        sta_preparation.check_views(views, state)
        name = sta_files.relative(global_row["TomoReconstructedTomogramDenoised"])
        asset = sta_assets.Registration(
            role="volume",
            source=MODEL,
            frame=state.series,
            origin="centered",
            hand=even.registration.hand,
            evidence="Predicted using independent even and odd frames. For annotation only",
        )
        header = sta_assets.inspect(work.path / name, asset)
        require(
            header.minimum < header.maximum
            and header.dimensions_xyz == even.header.dimensions_xyz,
            "missing structure or changed denoised grid",
        )
        ref = work.collect(name, "volume")
        volume = sta_assets.describe(
            work.revision,
            name,
            sta_files.Tree(files={name: ref}),
            asset,
            header,
            cmd.program,
        )
        sta_assets.compatible(even, volume)
        for item in (table, local):
            work.collect(item, "table")
        work.collect(folder + "/external/training/predict_config.json", "metadata")
        work.collect(folder + "/log.txt", "diagnostic")
        return sta_preparation.update(
            state,
            work,
            table,
            "denoised-annotation",
            "spheres",
            spec,
            maps={**state.maps, name: volume.model_dump(mode="json")},
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(
                root, [*sta_preparation.references(state), *sorted(names)]
            ),
            shape_zyx=list(sizes),
            model=MODEL,
            tiles_zyx=list(spec.tiles_zyx),
            next=["spheres"],
        ),
        [launch],
        run,
        retained=even.file.size + 32 * MIB,
        scratch=300 * MIB,
        memory=even.file.size * 8 + 1700 * MIB,
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    state = sta_movies.parent(root, c, req)
    raw = storage.encode(req.settings)
    if req.operation == "denoise-train":
        return _train(root, state, Train.model_validate_json(raw))
    return _predict(root, state, Predict.model_validate_json(raw))
