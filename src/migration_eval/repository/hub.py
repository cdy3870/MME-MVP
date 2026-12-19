"""MR-1: the Hugging Face Hub API, as the model repository uses it.

Calls the Hub's REST API with `httpx` (already a dependency) rather than `huggingface_hub`:
the same endpoints, but every request goes through one `httpx.Client`, so tests replay saved
copies of real Hub responses through `httpx.MockTransport` (tests/repository/fixtures, recorded
by scripts/record_hub_fixtures.py).

    list_models(author=..., sort=...)   GET /api/models: pages follow the `Link: rel="next"` cursor
    model_info(repo)                    GET /api/models/{repo}?expand[]=...: card data, config,
                                        weight-file metadata (safetensors), gated, files
    file(repo, revision, path)          GET /{repo}/resolve/{revision}/{path}: config.json,
                                        README.md (the model card), model.safetensors.index.json

Every response is handed to `on_response(url, status, body)` before it is parsed, so the raw
store (raw.py) keeps each one by content hash. `url` is the URL asked for: for a file, the
stable `/{repo}/resolve/{commit}/{path}`, not the cache URL the Hub redirects to.

Rate limits and errors:
    * a token (`HF_TOKEN`) raises the Hub's limits and opens gated repos we were granted;
    * 429: wait for `Retry-After`, or the `RateLimit` header's reset (`t=`), then retry;
    * 5xx and network errors: retry with exponential backoff (1 s, 2 s, 4 s, ...);
    * a file we may not read (401/403, a gated repo) raises `AccessDenied`; a missing file
      (404) returns None.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any
from urllib.parse import quote

import httpx

HUB = "https://huggingface.co"

# What model_info asks the Hub to include.
INFO_EXPAND = (
    "sha", "lastModified", "downloads", "likes", "gated", "tags", "pipeline_tag", "library_name",
    "safetensors", "cardData", "siblings", "config", "createdAt",
)  # fmt: skip
# What list_models asks for: enough to decide on the list alone and to skip unchanged models.
LIST_EXPAND = ("sha", "lastModified", "downloads", "likes", "gated", "tags", "pipeline_tag", "library_name")

OnResponse = Callable[[str, int, bytes], None]


class HubError(Exception):
    """The Hub answered with an error we can't retry past."""


class AccessDenied(HubError):
    """401/403: a gated repo whose terms our token hasn't accepted, or no token."""


def _next_link(header: str | None) -> str | None:
    """The `rel="next"` URL of a `Link` header, or None."""
    if not header:
        return None
    match = re.search(r'<([^>]+)>;\s*rel="next"', header)
    return match.group(1) if match else None


def _wait_seconds(response: httpx.Response, attempt: int) -> float:
    """How long to wait before retrying a 429: Retry-After, else the RateLimit reset, else backoff."""
    retry_after = response.headers.get("retry-after")
    if retry_after and retry_after.isdigit():
        return float(retry_after)
    reset = re.search(r"t=(\d+)", response.headers.get("ratelimit", ""))
    if reset:
        return float(reset.group(1)) + 1
    return float(2**attempt)


class HubClient:
    def __init__(
        self,
        token: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        base_url: str = HUB,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        on_response: OnResponse | None = None,
        timeout: float = 30.0,
    ) -> None:
        headers = {"user-agent": "migration-eval-model-repository"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        self._client = httpx.Client(base_url=base_url, headers=headers, transport=transport, timeout=timeout, follow_redirects=True)
        self.max_retries = max_retries
        self.sleep = sleep
        self.on_response = on_response
        self.calls = 0  # requests sent, retries included

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HubClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- sending --

    def _get(self, url: str, params: list[tuple[str, str]] | None = None) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            self.calls += 1
            try:
                response = self._client.get(url, params=params)
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise HubError(f"GET {url}: {e}") from None
                self.sleep(float(2**attempt))
                continue
            if response.status_code == 429 and attempt < self.max_retries:
                self.sleep(_wait_seconds(response, attempt))
                continue
            if response.status_code >= 500 and attempt < self.max_retries:
                self.sleep(float(2**attempt))
                continue
            if self.on_response is not None:
                # The URL asked for, not the temporary cache URL a file redirects to: it is the
                # stable link (repo, commit, path) a fact's provenance should point at.
                asked = response.history[0].request.url if response.history else response.url
                self.on_response(str(asked), response.status_code, response.content)
            return response
        raise HubError(f"GET {url}: gave up after {self.max_retries + 1} attempts")  # pragma: no cover

    @staticmethod
    def _check(response: httpx.Response) -> None:
        if response.status_code in (401, 403):
            raise AccessDenied(f"{response.request.url}: {response.status_code} (gated, or no access with this token)")
        if response.status_code >= 400:
            raise HubError(f"{response.request.url}: HTTP {response.status_code}: {response.text[:200]}")

    # -- endpoints --

    def list_models(
        self,
        *,
        author: str | None = None,
        pipeline_tag: str | None = None,
        sort: str = "downloads",
        limit: int | None = None,
        page_size: int = 100,
    ) -> Iterator[dict[str, Any]]:
        """Models, most-downloaded first by default, following the pages until `limit`."""
        params: list[tuple[str, str]] = [("sort", sort), ("direction", "-1"), ("limit", str(min(page_size, limit or page_size)))]
        if author:
            params.append(("author", author))
        if pipeline_tag:
            params.append(("pipeline_tag", pipeline_tag))
        params += [("expand[]", e) for e in LIST_EXPAND]
        url: str | None = "/api/models"
        seen = 0
        while url is not None:
            response = self._get(url, params)
            self._check(response)
            for entry in response.json():
                yield entry
                seen += 1
                if limit is not None and seen >= limit:
                    return
            url, params = _next_link(response.headers.get("link")), None  # the cursor URL carries its own query

    def model_info(self, repo: str) -> dict[str, Any]:
        """One model's metadata, at its latest commit."""
        response = self._get(f"/api/models/{quote(repo, safe='/')}", [("expand[]", e) for e in INFO_EXPAND])
        self._check(response)
        return response.json()

    def file(self, repo: str, revision: str, path: str) -> bytes | None:
        """A file at a commit; None if the repo has no such file."""
        response = self._get(f"/{quote(repo, safe='/')}/resolve/{revision}/{quote(path)}")
        if response.status_code == 404:
            return None
        self._check(response)
        return response.content


def has_file(info: Mapping[str, Any], path: str) -> bool:
    return any(s.get("rfilename") == path for s in info.get("siblings") or [])
