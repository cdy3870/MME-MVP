"""MR-1: the Hub client, against recorded real responses, and its retries and rate-limit waits."""

from __future__ import annotations

import json

import httpx
import pytest

from migration_eval.repository.hub import AccessDenied, HubClient, HubError, has_file
from migration_eval.repository.raw import RawStore

# tests/ has no __init__.py files, so pytest puts this directory on sys.path (prepend mode).
from hub_replay import Replay


def test_list_follows_the_link_cursor_across_pages():
    replay = Replay()
    with HubClient(transport=replay.transport()) as hub:
        models = list(hub.list_models(author="Qwen", pipeline_tag="text-generation", limit=3, page_size=2))
    assert len(models) == 3 and all(m["id"].startswith("Qwen/") for m in models)
    assert len(replay.requests) == 2  # page one, then the cursor URL from its Link header
    assert "cursor=" in replay.requests[1]
    assert all({"sha", "downloads", "likes", "tags", "pipeline_tag"} <= set(m) for m in models)


def test_model_info_has_what_the_rules_and_mr2_need():
    with HubClient(transport=Replay().transport()) as hub:
        info = hub.model_info("Qwen/Qwen3-8B")
    assert info["safetensors"]["total"] > 8e9  # parameters from the weight files
    assert info["cardData"]["license"] == "apache-2.0"
    assert info["config"]["architectures"] == ["Qwen3ForCausalLM"]
    assert has_file(info, "model.safetensors.index.json") and has_file(info, "config.json")


def test_files_follow_the_redirect_and_are_kept_raw(tmp_path):
    raw = RawStore(tmp_path)
    with HubClient(transport=Replay().transport(), on_response=raw.save) as hub:
        sha = hub.model_info("Qwen/Qwen3-8B")["sha"]
        config = json.loads(hub.file("Qwen/Qwen3-8B", sha, "config.json"))
        card = hub.file("Qwen/Qwen3-8B", sha, "README.md").decode()
    assert config["max_position_embeddings"] == 40960
    assert "Qwen3" in card
    # Every response body is kept once, by content hash, with where and when it came from.
    assert raw.read(raw.last.sha256).decode() == card
    assert raw.last.url.endswith("README.md") and raw.last.status == 200
    assert len(raw.history()) == 3  # info, config, card (redirects aren't kept: the client follows them)


def test_gated_files_are_access_denied_and_missing_files_none():
    replay = Replay()
    with HubClient(transport=replay.transport()) as hub:
        info = hub.model_info("meta-llama/Llama-3.1-8B-Instruct")
        assert info["gated"] == "manual"
        with pytest.raises(AccessDenied):
            hub.file("meta-llama/Llama-3.1-8B-Instruct", info["sha"], "config.json")
        assert hub.file("Qwen/Qwen3-8B", "deadbeef", "nope.json") is None  # 404


def _sequence(*responses: httpx.Response):
    """A handler answering successive requests with these responses, the last one repeatedly."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return responses[min(len(calls) - 1, len(responses) - 1)]

    return handler, calls


def test_429_waits_for_retry_after_then_the_ratelimit_reset():
    handler, calls = _sequence(
        httpx.Response(429, headers={"retry-after": "7"}),
        httpx.Response(429, headers={"ratelimit": '"api";r=0;t=42'}),
        httpx.Response(200, json={"id": "a/b", "sha": "1"}),
    )
    waits: list[float] = []
    with HubClient(transport=httpx.MockTransport(handler), sleep=waits.append) as hub:
        assert hub.model_info("a/b")["sha"] == "1"
    assert waits == [7.0, 43.0] and len(calls) == 3


def test_server_errors_back_off_then_give_up():
    handler, calls = _sequence(httpx.Response(503))
    waits: list[float] = []
    with HubClient(transport=httpx.MockTransport(handler), sleep=waits.append, max_retries=3) as hub:
        with pytest.raises(HubError, match="503"):
            hub.model_info("a/b")
    assert waits == [1.0, 2.0, 4.0] and len(calls) == 4


def test_network_errors_are_retried():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, json={"id": "a/b"})

    waits: list[float] = []
    with HubClient(transport=httpx.MockTransport(handler), sleep=waits.append) as hub:
        assert hub.model_info("a/b")["id"] == "a/b"
    assert waits == [1.0, 2.0]


def test_token_is_sent_as_a_bearer_header():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={})

    with HubClient("hf_test", transport=httpx.MockTransport(handler)) as hub:
        hub.model_info("a/b")
    with HubClient(transport=httpx.MockTransport(handler)) as hub:
        hub.model_info("a/b")
    assert seen == ["Bearer hf_test", None]


def test_raw_store_keeps_each_body_once(tmp_path):
    raw = RawStore(tmp_path)
    a = raw.save("https://x/1", 200, b"same")
    b = raw.save("https://x/2", 200, b"same")
    assert a.sha256 == b.sha256 and len(list((tmp_path / "objects").iterdir())) == 1
    assert [r.url for r in raw.history()] == ["https://x/1", "https://x/2"]
