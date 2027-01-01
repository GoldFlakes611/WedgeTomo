"""One local WarpTools manager and one scoped native worker.

Executed by file with python -I under the process guardian. Keep the launcher
independent of the project, GPU placement and the scientific result reader.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def commands(
    mode: str,
    pitch: str,
    dose: str,
    phase: bool,
    amplitude: str,
    defocus_max: str,
    window: str = "512",
) -> tuple[list[str], list[str]]:
    if window not in ("256", "512") or (window != "512" and mode != "ctf"):
        raise ValueError("unsupported Warp fit window")
    if mode not in ("motion", "dose", "ctf") or (phase and mode != "ctf"):
        raise ValueError("unsupported Warp operation")
    # CreateSettings.cs negates the positive movie total when storing XML.
    # A negative CLI argument would instead apply that dose to every frame.
    if (mode == "dose" and not float(dose) > 0) or (mode != "dose" and dose != "0"):
        raise ValueError("unexpected Warp frame exposure")
    settings = [
        "create_settings",
        "--folder_processing",
        "proc",
        "--folder_data",
        "movies",
        "--extension",
        "*.mrc",
        "--angpix",
        pitch,
        "--bin",
        "0",
        "--exposure",
        dose,
        "--output",
        "frame.settings",
    ]
    op = "fs_ctf" if mode == "ctf" else "fs_motion"
    manager = [op, "--settings", "frame.settings"]
    if mode == "ctf":
        if amplitude not in ("0.07", "0.1") or defocus_max not in ("5", "8"):
            raise ValueError("unsupported Warp optics or defocus range")
        manager += [
            "--window",
            window,
            "--range_min",
            "30",
            "--range_max",
            "10",
            "--defocus_min",
            "0.5",
            "--defocus_max",
            defocus_max,
            "--voltage",
            "300",
            "--cs",
            "2.7",
            "--amplitude",
            amplitude,
            "--grid",
            "1x1x1",
        ]
        if phase:
            manager.append("--fit_phase")
    else:
        manager += [
            "--range_min",
            "500",
            "--range_max",
            "10",
            "--bfac",
            "-500",
            "--grid",
            "1x1x3",
            "--averages",
            "--average_halves",
            "--skip_first",
            "0",
            "--skip_last",
            "0",
        ]
    manager += ["--device_list", "0", "--perdevice", "1", "--external_provisioner"]
    return settings, manager


def run(
    launcher: str,
    worker: str,
    mode: str,
    count: int,
    pitch: str,
    dose: str,
    phase: bool,
    amplitude: str,
    defocus_max: str,
    window: str = "512",
) -> None:
    settings, manager = commands(
        mode, pitch, dose, phase, amplitude, defocus_max, window
    )
    os.chdir("warp-" + mode)
    if (
        Path("proc").exists()
        or Path("frame.settings").exists()
        or not 1 <= count <= 4096
        or sorted(p.name for p in Path("movies").iterdir())
        != [f"v{i:04}.mrc" for i in range(count)]
    ):
        raise ValueError("expected a fresh Warp queue with ordered movies")
    cpu = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    cpu.pop("CUDA_INJECTION64_PATH", None)
    subprocess.run([launcher, *settings], env=cpu, check=True)
    _queue(launcher, worker, count, manager)


def tilt_commands(pitch: str, reconstruct: bool) -> tuple[list[str], ...]:
    settings = ["--settings", "tilt.settings"]
    if reconstruct:
        return (
            [
                "ts_reconstruct",
                *settings,
                "--angpix",
                pitch,
                "--dont_invert",
                "--dont_mask",
                "--subvolume_size",
                "64",
                "--subvolume_padding",
                "1",
                "--device_list",
                "0",
                "--perdevice",
                "1",
                "--external_provisioner",
            ],
        )
    return (
        [
            "create_settings",
            "--folder_data",
            "data",
            "--folder_processing",
            "proc",
            "--extension",
            "*.tomostar",
            "--angpix",
            pitch,
            "--bin",
            "0",
            "--exposure",
            "0",
            "--tomo_dimensions",
            "512x512x128",
            "--output",
            "tilt.settings",
        ],
        [
            "ts_import_alignments",
            *settings,
            "--alignments",
            "align",
            "--alignment_angpix",
            pitch,
            "--min_fov",
            "0",
        ],
        ["filter_quality", *settings, "--histograms"],
    )


def tilt_series(launcher: str, worker: str, mode: str, pitch: str) -> None:
    os.chdir("tilts")
    if Path("proc").exists() or Path("tilt.settings").exists():
        raise ValueError("expected a new tilt series")
    if mode == "import":
        import pwd

        # The qualified package launcher resolves its bin and lib below
        # the account home. Keep writes and the CPU work in this attempt.
        cpu = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "-1",
            "HOME": pwd.getpwuid(os.geteuid()).pw_dir,
            "TMPDIR": str(Path.cwd().parent),
        }
        cpu.pop("CUDA_INJECTION64_PATH", None)
        for i, args in enumerate(tilt_commands(pitch, False)):
            with Path(f"import-{i}.log").open("xb") as log:
                subprocess.run(
                    [launcher, *args],
                    env=cpu,
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if i == 1:
                shutil.copyfile("proc/S4.xml", "import.xml")
                shutil.copyfile("proc/processed_items.json", "import.json")
    elif mode == "reconstruct":
        Path("proc").mkdir()
        shutil.copyfile("transferred.xml", "proc/S4.xml")
        shutil.copyfile("import.settings", "tilt.settings")
        _queue(launcher, worker, 1, tilt_commands(pitch, True)[0])
    else:
        raise ValueError("unsupported tilt operation")


def _queue(launcher: str, worker: str, count: int, manager: list[str]) -> None:
    folder = Path("proc").resolve()
    queue = folder / "tasks"
    if queue.exists():
        raise ValueError("expected an empty work queue")
    cpu = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    cpu.pop("CUDA_INJECTION64_PATH", None)
    root = Path(worker).parent.parent
    gpu = dict(
        os.environ,
        PATH=f"{root}/bin:{os.environ['PATH']}",
        LD_LIBRARY_PATH=f"{root}/lib:{root}/bin:/usr/lib/wsl/lib",
        DOTNET_ROOT=f"{root}/lib/dotnet",
    )
    # The built-in local provisioner can kill the worker before CUPTI flush.
    # The external queue lets the same worker exit after observing no work.
    control = subprocess.Popen([launcher, *manager], env=cpu)
    process: subprocess.Popen[bytes] | None = None
    try:
        deadline = time.monotonic() + 60
        while len(list((queue / "pending").glob("*.json"))) < count:
            if control.poll() is not None or time.monotonic() > deadline:
                raise ValueError("WarpTools did not enqueue all projections")
            time.sleep(0.02)
        args = [worker, "-d", "0", "-q", str(queue), "--log-dir", str(folder / "logs")]
        with Path("worker.log").open("xb") as log:
            process = subprocess.Popen(
                args, env=gpu, stdout=log, stderr=subprocess.STDOUT
            )
            while process.poll() is None or control.poll() is None:
                if process.poll() or control.poll():
                    raise ValueError(
                        f"Warp worker {process.returncode}, manager {control.returncode}"
                    )
                if (
                    process.poll() == 0
                    and len(list((queue / "done").glob("*.json"))) != count
                ):
                    raise ValueError("incomplete Warp task results")
                time.sleep(0.025)
            if process.wait() or control.wait():
                raise ValueError("unsuccessful Warp worker or manager")
        if (
            queue / "logs" / f"local-{process.pid}-gpu0.exit"
        ).read_bytes() != b"queue empty":
            raise ValueError("unconfirmed Warp worker exit")
        Path("complete").write_text(f"{process.pid} {count}\n", encoding="ascii")
    finally:
        for child in (process, control):
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == "__main__":
    # Keep interrupted Warp commands from leaving diagnostic sockets or
    # debugger FIFOs behind. These settings apply only to this process tree.
    os.environ["DOTNET_EnableDiagnostics_IPC"] = "0"
    os.environ["DOTNET_EnableDiagnostics_Debugger"] = "0"
    if len(sys.argv) == 5:
        _, tool, binary, operation, angpix = sys.argv
        tilt_series(tool, binary, operation, angpix)
        sys.exit(0)
    _, tool, binary, operation, n, angpix, exposure, fit, amp, limit, window = sys.argv
    if fit not in ("0", "1"):
        raise ValueError("invalid phase flag")
    run(
        tool,
        binary,
        operation,
        int(n),
        angpix,
        exposure,
        fit == "1",
        amp,
        limit,
        window,
    )
