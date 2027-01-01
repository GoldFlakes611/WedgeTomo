"""Native directory views over existing artifacts and project external references.

The logical path used by a native reader belongs to the consumer. References
are always to the containing revision and role of the original bytes. A job
may update only its own files. Mutable tables and metadata are private copies.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from . import science as s
from . import sta_jobs, storage
from .execution import Execution, Product
from .geometry import require
from .measured import Name, Record, Sha
from .storage import Record as Document

Kind = Literal[
    "movie",
    "gain",
    "mdoc",
    "table",
    "optics",
    "trajectory",
    "metadata",
    "view",
    "odd",
    "even",
    "power",
    "motion",
    "ctf",
    "aligned",
    "volume",
    "half",
    "template",
    "reference",
    "mask",
    "soft-mask",
    "image",
    "weights",
    "model",
    "checkpoint",
    "fsc",
    "diagnostic",
    "intermediate",
    "placeholder",
    "selection",
]


def relative(name: str) -> str:
    require(
        name
        and "\\" not in name
        and ":" not in name
        and all(k not in ("", ".", "..") for k in name.split("/"))
        and name.split("/")[0] not in {".tmp", ".products", ".home"},
        f"expected a project-relative native file name, got {name!r}",
    )
    return name


class File(Record):
    revision: s.Identity
    role: Name
    kind: Kind
    sha256: Sha
    size: int
    external: bool = False

    def removable(self, name: str) -> bool:
        # The native Warp dummy MRC is a required member of its optimisation
        # set. Early exports used the same role as the optional IMOD stack.
        return (
            self.kind == "intermediate" and name.endswith(".st") and not self.external
        )

    def path(self, root: Path, db: sqlite3.Connection, name: str) -> Path:
        keys = self.revision, self.role
        if self.external:
            record = db.execute(
                """SELECT path,size,sha256 FROM sta_origins JOIN external_refs
                   USING(revision,path) WHERE revision=? AND role=?""",
                keys,
            ).fetchone()
            require(record, f"{name}: relink missing external {self.kind}")
            path = Path(record["path"])
        else:
            record = db.execute(
                "SELECT * FROM artifacts WHERE revision=? AND role=?", keys
            ).fetchone()
            require(
                record and record["retention"] == "retained",
                f"restore {self.kind} {name}",
            )
            path = storage.location(root, record)
        require(
            record["size"] == self.size and record["sha256"] == self.sha256,
            f"conflicting identity for {self.kind} {name}",
        )
        return path

    def locate(self, root: Path, name: str, *, verify: bool = False) -> Path:
        with storage.transaction(root, reading=True) as db:
            path = self.path(root, db, name)
        _check(path, self, name, verify)
        return path


def _check(path: Path, ref: File, name: str, verify: bool) -> storage.FileVersion:
    from . import sta_io

    stamp = storage.version(path)
    repair = "relink" if ref.external else "restore or regenerate"
    label = f"{ref.kind} {name} ({ref.revision}/{ref.role})"
    if not stamp:
        raise ValueError(f"missing {label}, {repair}")
    require(
        stamp.size == ref.size and (not verify or sta_io.verify(path) == ref.sha256),
        f"incomplete or changed {label}, {repair}",
    )
    return stamp


class Tree(Record):
    format: Literal["wedge.native-files/1"] = "wedge.native-files/1"
    files: dict[Name, File]

    @model_validator(mode="after")
    def distinct(self) -> Self:
        for name in self.files:
            parts = relative(name).split("/")
            require(
                not any(
                    "/".join(parts[:i]) in self.files for i in range(1, len(parts))
                ),
                f"native file and directory collide at {name}",
            )
        return self

    def need(self, name: str, kind: Kind | None = None) -> File:
        ref = self.files.get(name)
        if not ref or (kind and ref.kind != kind):
            raise ValueError(
                f"expected {kind or 'native file'} {name}, import or relink this input"
            )
        return ref

    def inputs(
        self, root: Path, names: Iterable[str] | None = None, *, verify: bool = False
    ) -> dict[str, Path]:
        keys = list(self.files if names is None else names)
        with storage.transaction(root, reading=True) as db:
            paths = {n: self.need(n).path(root, db, n) for n in keys}
        for n, path in paths.items():
            _check(path, self.files[n], n, verify)
        return paths

    def preview(self, root: Path, names: Iterable[str] | None = None) -> list[str]:
        """Report all unavailable components without reading large image payloads."""
        missing = []
        with storage.transaction(root, reading=True) as db:
            for name in self.files if names is None else names:
                try:
                    ref = self.need(name)
                    _check(ref.path(root, db, name), ref, name, False)
                except (ValueError, OSError) as exc:
                    missing.append(str(exc))
        return missing


def tree(root: Path, revision: str) -> Tree:
    value = sta_jobs.inspect(root, revision).result.get("tree")
    require(value, f"{revision} has no registered native files")
    return Tree.model_validate_json(storage.encode(value))


def _role(name: str, external: bool) -> str:
    from hashlib import sha256

    suffix = Path(name).suffix
    extension = suffix if re.fullmatch(r"\.[a-zA-Z0-9_-]{1,10}", suffix) else ""
    prefix = "external-" if external else "asset-"
    return prefix + sha256(name.encode()).hexdigest()[:32] + extension


def register(
    ctx: Execution, db: sqlite3.Connection, revision: str, product: Product
) -> None:
    """Publish the role and dependency indexes in the revision transaction."""
    if not product.payload or not product.payload.members[0].analysis:
        raise ValueError("missing STA result")
    result = product.payload.members[0].analysis.result
    if "tree" not in result:
        require(not ctx.sta_external, "missing external input records")
        return
    view = Tree.model_validate_json(storage.encode(result["tree"]))
    entries = result.get("entries")
    if isinstance(entries, dict):
        for pid, record in entries.items():
            if isinstance(record, dict) and record.get("fingerprint"):
                require(
                    record["particle"] == pid, "image index conflicts with particle"
                )
                db.execute(
                    "INSERT INTO sta_extractions VALUES(?,?,?)",
                    (record["fingerprint"], revision, pid),
                )
    managed = set()
    registered = set()
    for name, ref in view.files.items():
        if ref.revision == revision:
            if ref.external and ref.role not in registered:
                path = ctx.sta_external[ref.role]
                db.execute(
                    "INSERT OR IGNORE INTO external_refs VALUES(?,?,?)",
                    (revision, str(path), ref.sha256),
                )
                db.execute(
                    "INSERT INTO sta_origins VALUES(?,?,?,?)",
                    (revision, ref.role, str(path), ref.size),
                )
                registered.add(ref.role)
            if not ref.external:
                managed.add(ref.role)
        ref.path(ctx.root, db, name)
        db.execute(
            "INSERT INTO sta_links VALUES(?,?,?,?,?,?)",
            (revision, name, ref.kind, ref.revision, ref.role, int(ref.external)),
        )
    require(
        ctx.sta_external.keys() == registered
        and product.files.keys() - {"record.json"} == managed,
        "incomplete native file index",
    )


class Work:
    """A private, supervised, project-local writable tree, retired with the attempt."""

    def __init__(self, ctx: Execution) -> None:
        self.ctx = ctx
        self.revision = str(ctx.plan["work_owner"]["revision"])
        self.path = ctx.directory / "sta-work"
        self.path.mkdir(mode=0o700)
        for sub in (".home", ".tmp", ".products"):
            (self.path / sub).mkdir()
        self.files: dict[str, File] = {}
        self.output: dict[str, Path] = {}

    @property
    def tree(self) -> Tree:
        return Tree(files=dict(sorted(self.files.items())))

    def _verify(self, source: Path, ref: File, name: str) -> None:
        from . import sta_io

        self.ctx.check()
        stamp = _check(source, ref, name, False)
        require(
            sta_io.verify(source, self.ctx.check) == ref.sha256
            and storage.version(source) == stamp,
            f"changed {ref.kind} {name}, relink or restore its original contents",
        )
        self.ctx.bound_files[source] = stamp

    def stage(self, name: str, source: Path, *, writable: bool = False) -> Path:
        target = self.path / relative(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if writable:
            with source.open("rb") as src, target.open("xb") as dest:
                shutil.copyfileobj(src, dest, length=1024 * 1024)
        else:
            target.symlink_to(source.absolute())
        return target

    def external(
        self,
        name: str,
        source: Path,
        kind: Kind,
        sha256: str,
        *,
        stage: bool = True,
        writable: bool = False,
    ) -> File:
        require(
            source.is_absolute() and storage.regular(source),
            f"missing external {kind} {name}",
        )
        ref = File(
            revision=self.revision,
            role=_role(relative(name), True),
            kind=kind,
            sha256=sha256,
            size=source.stat().st_size,
            external=True,
        )
        self._verify(source, ref, name)
        self.ctx.sta_external[ref.role] = source
        self.files[name] = ref
        if stage:
            self.stage(name, source, writable=writable)
        return ref

    def bind(
        self,
        view: Tree,
        names: Iterable[str] | None = None,
        *,
        copies: Iterable[str] = (),
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        paths = view.inputs(self.ctx.root, names)
        private = set(copies)
        for name, source in paths.items():
            ref = view.files[name]
            self._verify(source, ref, name)
            target = aliases.get(name, name) if aliases else name
            require(target not in self.files, f"conflicting native inputs {target}")
            self.files[target] = ref
            self.stage(target, source, writable=name in private)

    def collect(self, name: str, kind: Kind, *, path: Path | None = None) -> File:
        """Preserve a new file once, replacing only the local binding of a copied table."""
        source = path if path is not None else self.path / relative(name)
        require(
            source.resolve().is_relative_to(self.path) and storage.regular(source),
            f"expected a completed {kind} {name}",
        )
        role = _role(relative(name), False)
        target = self.path / ".products" / role
        require(not target.exists(), f"duplicate output {name}")
        source.rename(target)
        from . import sta_io

        self.ctx.check()
        ref = File(
            revision=self.revision,
            role=role,
            kind=kind,
            sha256=sta_io.verify(target, self.ctx.check),
            size=target.stat().st_size,
        )
        self.output[role] = target
        self.files[name] = ref
        return ref

    def command(self, env: Mapping[str, str]) -> str:
        return self.ctx.run(native_env=dict(env))


def export(
    root: Path, revision: str, destination: Path, names: Iterable[str] | None = None
) -> Document:
    """Make a separate editable native directory, with no links back to the project."""
    from . import capacity

    target = destination.absolute()
    require(
        not target.is_relative_to(root.resolve()),
        "choose a new directory outside the project",
    )
    view = tree(root, revision)
    paths = view.inputs(root, names, verify=True)
    amount = sum(view.files[key].size for key in paths)
    capacity.check_space(target.parent, amount + capacity.reserve_bytes())
    target.mkdir(mode=0o700)
    made: list[Path] = []
    try:
        for name, path in paths.items():
            dest = target / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with path.open("rb") as src, dest.open("xb") as out:
                made.append(dest)
                shutil.copyfileobj(src, out, length=1024 * 1024)
                os.fsync(out.fileno())
            _check(dest, view.files[name], name, True)
    except BaseException:
        for file in made:
            file.unlink(missing_ok=True)
        for folder in sorted(
            (d for d in target.rglob("*") if d.is_dir()), reverse=True
        ):
            if not any(folder.iterdir()):
                folder.rmdir()
        if not any(target.iterdir()):
            target.rmdir()
        raise
    return {
        "revision": revision,
        "files": list(paths),
        "bytes": amount,
        "directory": str(target),
    }
