"""MR-1: every raw Hub response, kept by content hash, so a fact can be traced back (MR-4).

    <dir>/objects/<sha256>     the response body, stored once however often it is fetched
    <dir>/index.jsonl          one line per fetch: {url, status, fetched_at, sha256, size}

A fact extracted later (MR-2) records the `sha256` of the body it came from and the fetch's
URL and time, which is what MR-4's provenance fields hold. The bodies are public Hub metadata
and model cards, not partner data.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class RawRef:
    url: str
    status: int
    fetched_at: str  # ISO 8601, UTC
    sha256: str
    size: int


class RawStore:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._objects = self.directory / "objects"
        self._objects.mkdir(parents=True, exist_ok=True)
        self._index = self.directory / "index.jsonl"
        self.latest: dict[str, RawRef] = {}  # url -> the last fetch of it, this session
        self.last: RawRef | None = None  # the most recent fetch: what a caller just received

    def save(self, url: str, status: int, body: bytes, now: datetime | None = None) -> RawRef:
        digest = hashlib.sha256(body).hexdigest()
        path = self._objects / digest
        if not path.exists():
            fd, temp = tempfile.mkstemp(dir=self._objects, suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                f.write(body)
            os.replace(temp, path)
        ref = RawRef(url, status, (now or datetime.now(timezone.utc)).isoformat(), digest, len(body))
        with open(self._index, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ref)) + "\n")
        self.latest[url] = ref
        self.last = ref
        return ref

    def read(self, sha256: str) -> bytes:
        return (self._objects / sha256).read_bytes()

    def history(self) -> list[RawRef]:
        """Every fetch recorded, oldest first."""
        if not self._index.exists():
            return []
        return [RawRef(**json.loads(line)) for line in self._index.read_text(encoding="utf-8").splitlines() if line]
