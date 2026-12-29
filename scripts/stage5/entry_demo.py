"""Generate a small native IMOD pair, import it offline and reopen the export."""

import argparse
import hashlib
import json
from pathlib import Path

import mrcfile
import numpy as np

from wedgetomo import intake, snapshot

ANGLES = (-56, -41, -24, -9, 0, 0, 17, 31, 49)
ORDER = (9, 7, 5, 3, 2, 1, 4, 6, 8)
SERIES = "signed-angles"


def asset(path: Path) -> dict[str, str]:
    return dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def generate(folder: Path) -> Path:
    """Synthesize a noncentral marker, distinct frames and an excluded zero-degree view."""
    folder.mkdir()
    path = folder / "example.mrc"
    xf = folder / "example.xf"
    angles = folder / "example.tlt"
    xforms = []
    images = []
    views = []
    planes = []
    ids = []
    y, x = np.indices((64, 64))
    for i, (rank, angle) in enumerate(zip(ORDER, ANGLES, strict=True)):
        uid = f"v{rank:02}"
        ids.append(uid)
        pixels = (0.01 * x + 0.02 * y + (i + 1) * x * y / 1000).astype("<f4")
        pixels[25, 41] = 1200 + i
        images.append(pixels)
        planes.append(
            dict(view=uid, sha256=hashlib.sha256(pixels.tobytes()).hexdigest())
        )
        views.append(
            dict(
                id=uid,
                acquisition=rank,
                section=i,
                tilt_deg=angle,
                prior_e_A2=1.5 * (rank - 1),
                exposure_e_A2=1.5,
                exclusion="retaken" if rank == 1 else None,
            )
        )
        xforms.append(f"0 1 -1 0 {3 - i} {i - 2}")
    with mrcfile.new(path) as handle:
        handle.set_data(np.stack(images))
        handle.set_image_stack()
        handle.voxel_size = 2.5
    xf.write_text("\n".join(xforms) + "\n", encoding="ascii")
    angles.write_text("".join(f"{angle}\n" for angle in ANGLES), encoding="ascii")
    stack = asset(path)
    source = dict(
        kind="unaligned",
        encoding="mrc2014-f32",
        xy=[64, 64],
        pitch_A=2.5,
        sampling_note="Synthetic square pixels, stored row toward positive Y",
        axis_deg=90,
        optics=dict(voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.07),
        views=views,
        planes=planes,
        file=stack,
        state="motion-corrected-unweighted-no-ctf",
        gain_applied=False,
        preparation="Synthetic unweighted projection averages without motion",
    )
    result = dict(
        format="wedge.intake/2",
        series=SERIES,
        source=source,
        native=dict(
            profile="imod-xf-5.1.12",
            files=[asset(xf), asset(angles)],
            source_sha256=stack["sha256"],
            views=ids,
        ),
    )
    request = folder / "intake.json"
    request.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    return request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new folder for example files")
    parser.add_argument(
        "--project", type=Path, help="optionally import into this existing project"
    )
    args = parser.parse_args()
    out: Path = args.output
    out.mkdir()
    manifest = generate(out / "original")
    report = intake.inspect(manifest)
    if (
        report.status != "verified"
        or len(report.selected) != 8
        or report.views[5].exclusion != "retaken"
    ):
        raise ValueError(f"unexpected entry assessment {report.issues}")
    first = report.views[0].transform
    if not first or first.forward(41.0, 25.0) != (28.0, 20.0):
        raise ValueError("wrong XF handedness, origin or order")
    print(f"{manifest}   {len(report.selected)} selected   (41,25) -> (28,20) px")
    project: Path | None = args.project
    if project is None:
        return
    preview = intake.preview(project, manifest)
    result = intake.ingest(project, manifest, expected=preview["receipt"])
    if result["state"] != "succeeded":
        raise RuntimeError(result["detail"])
    file = project / result["metadata_snapshot"]["path"]
    data = snapshot.read(file)
    if data.header.provenance.execution.commands:
        raise ValueError("import unexpectedly executed a native command")
    print(f"Snapshot {file}")
    intake.export_native(data, project, out / "restored")
    if intake.inspect(out / "restored/intake.json") != report:
        raise ValueError("entry differs after export")
    print(f"Reopened {out / 'restored/intake.json'}")


if __name__ == "__main__":
    main()
