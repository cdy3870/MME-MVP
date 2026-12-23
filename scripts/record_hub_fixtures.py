"""Record real Hugging Face Hub responses for the model repository's tests (MR-1).

The tests replay these through `httpx.MockTransport`, so a change in what the Hub returns shows
up as a failing test once the fixtures are recorded again:

    python scripts/record_hub_fixtures.py             # MR-1: tests/repository/fixtures/hub_recording.json
    python scripts/record_hub_fixtures.py --variants  # MR-2: .../hub_recording_variants.json

Anonymous (no token), so the gated model's files are recorded as the 401 the Hub gives without
access. Only public model metadata, configs and model cards are recorded.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from migration_eval.repository.hub import HubClient  # noqa: E402

OUT = ROOT / "tests" / "repository" / "fixtures" / "hub_recording.json"
OUT_VARIANTS = ROOT / "tests" / "repository" / "fixtures" / "hub_recording_variants.json"

# MR-2: a family's variants (base, instruct, quantized copies by the maker and by others).
VARIANTS = (
    "Qwen/Qwen3-8B-Base",  # the base: no base_model
    "Qwen/Qwen3-8B-AWQ",  # the maker's AWQ copy (packed I32 weights)
    "Qwen/Qwen3-8B-FP8",  # the maker's FP8 copy
    "RedHatAI/Qwen3-8B-FP8-dynamic",  # another org's FP8 copy (compressed-tensors)
    "meta-llama/Llama-3.1-8B",  # a gated base: files are 401 without access
)
KEEP_HEADERS = ("content-type", "link", "location", "retry-after", "ratelimit", "ratelimit-policy", "x-repo-commit")

MAKER_MODEL = "Qwen/Qwen3-8B"  # a maker's model: info and its three files
OVER_CAP = "Qwen/Qwen2.5-72B-Instruct"  # 72B: over the 32B cap
GATED = "meta-llama/Llama-3.1-8B-Instruct"  # gated: info is public, files are 401 without access
GGUF_ONLY = "Qwen/Qwen3-8B-GGUF"  # no safetensors metadata
# A community fine-tune well below the popularity threshold (about 2.5k downloads, 5 likes when
# picked). The Hub only sorts downloads descending, so it is named rather than looked up.
COMMUNITY = "tokyotech-llm/Qwen3-Swallow-8B-SFT-v0.2"


class Recorder(httpx.BaseTransport):
    def __init__(self) -> None:
        self.inner = httpx.HTTPTransport()
        self.exchanges: list[dict] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self.inner.handle_request(request)
        body = response.read()
        self.exchanges.append({
            "url": str(request.url),
            "status": response.status_code,
            "headers": {k: v for k, v in response.headers.items() if k.lower() in KEEP_HEADERS},
            "body": body.decode("utf-8", errors="replace"),
        })  # fmt: skip
        # The body is already decompressed: drop the headers that describe the wire encoding.
        headers = [(k, v) for k, v in response.headers.items() if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")]
        return httpx.Response(response.status_code, headers=headers, content=body, request=request)


def record_variants() -> None:
    recorder = Recorder()
    with HubClient(transport=recorder) as hub:
        for repo in VARIANTS:
            info = hub.model_info(repo)
            for path in ("config.json", "README.md"):
                try:
                    hub.file(repo, info["sha"], path)
                except Exception:  # noqa: BLE001 - a gated repo's 401 is what we record
                    pass
    OUT_VARIANTS.write_text(json.dumps({
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "note": "Real anonymous responses from huggingface.co, recorded by scripts/record_hub_fixtures.py --variants.",
        "exchanges": recorder.exchanges,
    }, indent=1) + "\n")  # fmt: skip
    print(f"Wrote {len(recorder.exchanges)} exchanges to {OUT_VARIANTS} ({OUT_VARIANTS.stat().st_size // 1024} KB)")


def main() -> None:
    if "--variants" in sys.argv:
        return record_variants()
    recorder = Recorder()
    with HubClient(transport=recorder) as hub:
        list(hub.list_models(author="Qwen", pipeline_tag="text-generation", limit=3, page_size=2))  # two pages
        list(hub.list_models(pipeline_tag="text-generation", limit=5))
        info = hub.model_info(MAKER_MODEL)
        for path in ("config.json", "README.md", "model.safetensors.index.json"):
            hub.file(MAKER_MODEL, info["sha"], path)
        hub.model_info(OVER_CAP)
        gated = hub.model_info(GATED)
        try:
            hub.file(GATED, gated["sha"], "config.json")
        except Exception:  # noqa: BLE001 - the 401 is what we record
            pass
        hub.model_info(GGUF_ONLY)
        hub.model_info(COMMUNITY)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "note": "Real anonymous responses from huggingface.co, recorded by scripts/record_hub_fixtures.py.",
        "community_model": COMMUNITY,
        "exchanges": recorder.exchanges,
    }, indent=1) + "\n")  # fmt: skip
    print(f"Wrote {len(recorder.exchanges)} exchanges to {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
