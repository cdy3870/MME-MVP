"""Replay the recorded Hub responses (scripts/record_hub_fixtures.py) through httpx.MockTransport."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

RECORDING = Path(__file__).parent / "fixtures" / "hub_recording.json"
VARIANTS = Path(__file__).parent / "fixtures" / "hub_recording_variants.json"  # MR-2


def recording() -> dict:
    return json.loads(RECORDING.read_text())


class Replay:
    """A transport that answers each recorded URL with its recorded response, and counts calls.
    An unrecorded URL gets a 404, unless `extra` maps it to a response."""

    def __init__(self, extra: dict[str, httpx.Response] | None = None) -> None:
        data = recording()
        self.community = data["community_model"]
        exchanges = data["exchanges"] + json.loads(VARIANTS.read_text())["exchanges"]
        self.by_url = {e["url"]: e for e in exchanges}
        self.extra = extra or {}
        self.requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if url in self.extra:
            return self.extra[url]
        e = self.by_url.get(url)
        if e is None:
            return httpx.Response(404, json={"error": "not recorded"})
        return httpx.Response(e["status"], headers=e["headers"], content=e["body"].encode("utf-8"))

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def info(self, repo: str) -> dict:
        """The recorded model-info body for a repo."""
        prefix = f"https://huggingface.co/api/models/{repo}?"
        return json.loads(next(e["body"] for url, e in self.by_url.items() if url.startswith(prefix)))
