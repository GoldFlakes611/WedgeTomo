"""Move a nine-view IMOD alignment between local projects without running IMOD."""

import argparse
import json
from pathlib import Path

from entry_demo import ORDER, SERIES, generate

from wedgetomo import inspection, intake, projects, snapshot, storage, transfer
from wedgetomo.geometry import require


def publication(project: Path, result: storage.Record) -> tuple[Path, str]:
    require(result["state"] == "succeeded", result["detail"])
    receipt = result["metadata_snapshot"]
    return project / receipt["path"], receipt["sha256"]


def check(path: Path, digest: str) -> snapshot.Snapshot:
    data = snapshot.read(path, expected=digest)
    require(not data.header.provenance.execution.commands, "unexpected native command")
    member = data.members[SERIES]
    require(len(member.included) == 8, "expected eight included views")
    for index, (rank, view) in enumerate(zip(ORDER, member.views, strict=True)):
        expected = (28 - index, 20 + index)
        if view.transform is None or view.transform.forward(41, 25) != expected:
            raise ValueError(f"{view.id} expected {expected} px")
        require(view.id == f"v{rank:02}" and view.section == index, "wrong section")
        require(view.prior_e_A2 == (rank - 1) * 1.5, "incorrect cumulative dose")
        require((view.id in member.included) == (rank != 1), "wrong retake")
    return data


def send(project: Path, manifest: Path, parcel: Path) -> tuple[str, str]:
    preview = intake.preview(project, manifest)
    result = intake.ingest(project, manifest, expected=preview["receipt"])
    source, digest = publication(project, result)
    check(source, digest)
    parcel.mkdir()
    moved = parcel / "alignment.wtmd"
    storage_copy(source, moved, digest)
    table = transfer.links(moved, expected=digest).model_dump(mode="json")
    # Only the path changes. The role and the whole-file digest stay intact.
    for index, row in enumerate(table["files"]):
        dest = parcel / f"partner-{index:02}"
        storage_copy(project / row["path"], dest, row["sha256"])
        row["path"] = dest.name
    links = parcel / "links.json"
    links.write_text(json.dumps(table, indent=2) + "\n", encoding="utf8")
    print(f"Sent job {result['job']} and {len(table['files'])} named file partners")
    return digest, storage.digest(links)


def storage_copy(source: Path, dest: Path, digest: str) -> None:
    # This example copies only the small files generated above.
    with dest.open("xb") as out:
        out.write(source.read_bytes())
    require(storage.digest(dest) == digest, f"copy failed for {source}")


def receive(receiver: Path, parcel: Path, digest: str, links_sha: str) -> None:
    first = transfer.ingest(receiver, parcel / "alignment.wtmd", expected=digest)
    partial, partial_sha = publication(receiver, first)
    data = check(partial, partial_sha)
    require(
        all(a.locator == "unresolved" for a in data.members[SERIES].assets),
        "unexpected pixel access",
    )
    exclusion = inspection.field(partial, SERIES, "series.exclusion", view="v01")
    dose = inspection.field(partial, SERIES, "acquisition.prior_dose", view="v02")
    require(exclusion.value == "retaken" and dose.value == 1.5, "wrong dose history")
    print(
        f"Offline job {first['job']}   v01 {exclusion.value}   v02 prior {dose.value} {dose.field.unit}"
    )
    result = transfer.ingest(
        receiver,
        partial,
        expected=partial_sha,
        assets=parcel,
        relink=parcel / "links.json",
        relink_sha256=links_sha,
    )
    current, current_sha = publication(receiver, result)
    linked = check(current, current_sha)
    prior = data.header.provenance
    require(
        linked.header.provenance.transferred_from
        == (*prior.transferred_from, prior.source)
        and storage.digest(partial) == partial_sha,
        "lost transfer history",
    )
    for item in linked.members[SERIES].assets:
        require(snapshot.status(receiver, item) == "verified", f"missing {item.role}")
    print(
        f"Relinked job {result['job']}   9 mappings verified   (41,25) -> (28,20) px in section 0"
    )
    print(f"Snapshot {current}\nSHA-256 {current_sha}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for this example")
    parser.add_argument(
        "--project", type=Path, help="add the example to an existing, restored project"
    )
    args = parser.parse_args()
    output: Path = args.output
    output.mkdir()
    project: Path = args.project or output / "sender"
    home = output / "registry"
    if args.project is None:
        projects.create(home, project, "Example sender")
    parcel = output / "parcel"
    receipts = send(project, generate(output / "original"), parcel)
    receiver = output / "receiver"
    projects.create(home, receiver, "Example recipient")
    receive(receiver, parcel, *receipts)


if __name__ == "__main__":
    main()
