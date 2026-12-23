"""Local, project-owned tomography services."""

__version__ = "0.3.0"


def _source_inventory(directory: str) -> tuple[tuple[str, str], ...]:
    """Identify this package before importing any of its implementation modules."""
    import hashlib
    from pathlib import Path

    root = Path(directory).resolve().parent
    return tuple(
        (p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(root.rglob("*.py"))
    )


_loaded_sources = _source_inventory(__file__)
