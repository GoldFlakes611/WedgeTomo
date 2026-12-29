"""Local, project-owned tomography services."""

import hashlib
import sys
from importlib.machinery import FileFinder, SourceFileLoader
from pathlib import Path
from types import CodeType

__version__ = "0.5.0"


def _source_inventory(directory: str) -> tuple[tuple[str, str], ...]:
    """Identify this package before importing any of its implementation modules."""
    root = Path(directory).resolve().parent
    return tuple(
        (p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(root.rglob("*.py"))
    )


_loaded_sources = _source_inventory(__file__)

_inventory = dict(_loaded_sources)


class _SourceLoader(SourceFileLoader):
    """Compile our measured source bytes even if timestamp bytecode looks current."""

    def get_code(self, fullname: str) -> CodeType:
        path = self.get_filename(fullname)
        raw = self.get_data(path)
        if hashlib.sha256(raw).hexdigest() != _inventory.get(Path(path).name):
            raise ImportError(
                "WedgeTomo files changed during startup, restart the worker"
            )
        return self.source_to_code(raw, path)


# This package is distributed as Python sources. Restrict this finder to
# its own directory. External packages and unrelated imports keep their loaders.
for _directory in __path__:
    sys.path_importer_cache[_directory] = FileFinder(
        _directory, (_SourceLoader, [".py"])
    )
