"""Small, process-local proofs for repeated scientific previews only."""

import shutil
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from . import job_budget, profiles, storage
from .requests import Assessment, Request, Target, receipt
from .science import Member, MovieAcquisition
from .storage import FileVersion

# Do not hold model arrays, pixel data, open files or client-mutable responses.
MAX_ITEMS = 32
MAX_RESULT = 128 << 10
MAX_FILES = 128


@dataclass(frozen=True)
class _Verified:
    result: bytes
    cost: job_budget.Cost
    files: tuple[tuple[str, FileVersion], ...]
    encoding: str | None
    decoder: str | None

    def current(self, root: Path) -> bool:
        # This allowance includes each adapter's minimum free workspace.
        if self.cost.scratch > shutil.disk_usage(root).free:
            return False
        for name, observed in self.files:
            _, revision, role = name.split("/")
            path = storage.artifact_path(root, revision, role)
            if storage.version(path) != observed:
                return False
        return _decoder(self.encoding) == self.decoder


def _decoder(encoding: str | None) -> str | None:
    if not encoding:
        return None
    from .intake import readers

    return receipt([item.model_dump(mode="json") for item in readers(encoding)])


_recent: OrderedDict[str, _Verified] = OrderedDict()
_lock = threading.Lock()


@dataclass
class Query:
    root: Path
    context: str
    observed: dict[str, FileVersion] = field(default_factory=dict)

    @classmethod
    def begin(
        cls,
        root: Path,
        request: Request,
        profile: profiles.Profile,
        runtime: profiles.Runtime,
    ) -> "Query | None":
        version = storage.version(root / storage.DB)
        if version is None or not runtime.ready:
            return None
        context = receipt(
            [
                str(root),
                version,
                profiles.ADAPTER,
                profile.declaration(),
                request.model_dump(mode="json"),
                runtime.model_dump(mode="json"),
            ]
        )
        return cls(root, context)

    def key(self, target: Target, binding: str) -> str:
        return receipt([self.context, target.model_dump(mode="json"), binding])

    def lookup(self, key: str, costs: job_budget.Costs) -> Assessment | None:
        with _lock:
            proof = _recent.get(key)
            if proof is None:
                return None
            _recent.move_to_end(key)
        try:
            if not proof.current(self.root):
                return None
        except (OSError, ValueError, ImportError):
            # The full assessment supplies the underlying diagnostic.
            return None
        result = Assessment.model_validate_json(proof.result)
        costs.rows[result.series] = proof.cost
        costs.shared.update((name, v.size) for name, v in proof.files)
        return result

    def remember(
        self, key: str, member: Member, result: Assessment, cost: job_budget.Cost
    ) -> None:
        if len(member.assets) > MAX_FILES:
            return
        data = result.model_dump_json().encode()
        if len(data) > MAX_RESULT:
            return
        names = {a.path for a in member.assets}
        if not names.issubset(self.observed):
            return
        files = tuple((name, self.observed[name]) for name in sorted(names))
        # Verify the file identities still match their pre-hash observations.
        if any(storage.version(self.root / name) != v for name, v in files):
            return
        encoding = (
            member.acquisition.encoding
            if isinstance(member.acquisition, MovieAcquisition)
            else None
        )
        try:
            decoder = _decoder(encoding)
        except (OSError, ValueError, ImportError):
            return
        with _lock:
            _recent[key] = _Verified(data, cost, files, encoding, decoder)
            _recent.move_to_end(key)
            if len(_recent) > MAX_ITEMS:
                _recent.popitem(last=False)
