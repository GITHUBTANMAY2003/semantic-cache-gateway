"""App-level tests for the grey zone: tau_low <= similarity < tau_high hits only if the
verifier agrees. FakeEmbedder sets each similarity exactly; FakeVerifier sets the verifier's answer."""

from urllib.parse import unquote

import httpx
import pytest
from conftest import BASE, FakeEmbedder, FakeVerifier, vector_at

from gateway.cache import MemoryStore
from gateway.main import create_app

Q = "How do I reset my password?"
G = "what are the steps to reset my password"  # grey zone: 0.92
L = "how do I delete my account"  # below tau_low: 0.80
H = "password reset steps"  # above tau_high: 0.99
E = "how can I recover my password"  # exactly tau_low (read from settings in the embedder fixture)

RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "qwen2.5:1.5b",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "Click 'Forgot password'."}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


def req(text):
    return {"model": "qwen2.5:1.5b", "temperature": 0, "messages": [{"role": "user", "content": text}]}


class BrokenVerifier:
    def score(self, a, b):
        raise RuntimeError("verifier broke")


# A test can replace a fixture with @pytest.mark.parametrize("verifier", [...]):
# pytest then uses the given value instead of calling the fixture below.
@pytest.fixture
def store():
    return MemoryStore()


@pytest.fixture
def embedder(settings):
    return FakeEmbedder(
        {Q: BASE, G: vector_at(0.92), L: vector_at(0.80), H: vector_at(0.99), E: vector_at(settings.tau_low)}
    )


@pytest.fixture
def verifier():
    return FakeVerifier(0.9)


@pytest.fixture
async def client(settings, store, embedder, verifier):
    async with httpx.AsyncClient() as upstream_client:
        app = create_app(settings, http_client=upstream_client, store=store, embedder=embedder, verifier=verifier)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as test_client:
            yield test_client


async def test_grey_zone_verifier_agrees_is_verified_hit(client, upstream):
    route = upstream.post("/chat/completions").respond(200, json=RESPONSE)
    r1 = await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(G))
    assert r2.headers["x-cache"] == "HIT-VERIFIED"
    assert r2.headers["x-cache-similarity"] == "0.9200"
    assert r2.headers["x-cache-verifier"] == "0.9000"
    assert r2.json() == r1.json()
    assert route.call_count == 1
    s = (await client.get("/stats")).json()
    assert s["counts"]["HIT-VERIFIED"] == 1
    assert s["tokens_saved"] > 0


@pytest.mark.parametrize("verifier", [FakeVerifier(0.3)])
async def test_grey_zone_verifier_disagrees_is_miss(client, upstream, settings):
    settings.debug_headers = True  # MISS similarity/verifier headers are debug-only
    route = upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(G))
    assert r2.headers["x-cache"] == "MISS"
    assert route.call_count == 2
    assert r2.headers["x-cache-similarity"] == "0.9200"
    assert r2.headers["x-cache-verifier"] == "0.3000"


async def test_below_tau_low_is_miss_without_verifier(client, upstream, verifier, settings):
    settings.debug_headers = True  # MISS similarity header is debug-only
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(L))
    assert r2.headers["x-cache"] == "MISS"
    assert verifier.calls == []
    assert r2.headers["x-cache-similarity"] == "0.8000"
    assert "x-cache-verifier" not in r2.headers


async def test_above_tau_high_is_semantic_hit_without_verifier(client, upstream, verifier):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(H))
    assert r2.headers["x-cache"] == "HIT-SEMANTIC"
    assert verifier.calls == []


async def test_exactly_tau_low_calls_verifier(client, upstream, verifier):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    await client.post("/v1/chat/completions", json=req(E))
    assert len(verifier.calls) == 1


async def test_verifier_disabled_grey_zone_is_miss(client, upstream, settings, verifier):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    settings.verifier_enabled = False  # the app holds this same settings object
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(G))
    assert r2.headers["x-cache"] == "MISS"
    assert verifier.calls == []


async def test_verifier_gets_new_text_then_stored_prompt(client, upstream, verifier):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    await client.post("/v1/chat/completions", json=req(G))
    assert verifier.calls == [(G, Q)]


@pytest.mark.parametrize("verifier", [None])
async def test_no_verifier_grey_zone_is_miss(client, upstream):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(G))
    assert r2.status_code == 200
    assert r2.headers["x-cache"] == "MISS"


@pytest.mark.parametrize("verifier", [BrokenVerifier()])
async def test_verifier_error_fails_open(client, upstream):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(G))
    assert r2.status_code == 200
    assert r2.headers["x-cache"] == "BYPASS"


async def test_first_request_has_no_similarity_header(client, upstream):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    r = await client.post("/v1/chat/completions", json=req(Q))
    assert r.headers["x-cache"] == "MISS"
    assert "x-cache-similarity" not in r.headers


async def test_verified_hit_matched_prompt_only_with_debug(client, upstream, settings):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r_off = await client.post("/v1/chat/completions", json=req(G))
    assert r_off.headers["x-cache"] == "HIT-VERIFIED"
    # Without debug the hit still shows its scores, but not the other user's prompt.
    assert r_off.headers["x-cache-similarity"] == "0.9200"
    assert r_off.headers["x-cache-verifier"] == "0.9000"
    assert "x-cache-matched-prompt" not in r_off.headers
    settings.debug_headers = True
    r_on = await client.post("/v1/chat/completions", json=req(G))
    assert unquote(r_on.headers["x-cache-matched-prompt"]) == Q


async def test_miss_has_no_score_headers_without_debug(client, upstream):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(L))
    assert r2.headers["x-cache"] == "MISS"
    assert "x-cache-similarity" not in r2.headers
    assert "x-cache-verifier" not in r2.headers


async def test_bypass_reason_header_only_with_debug(client, upstream, settings):
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    hot = {**req(Q), "temperature": 0.9}
    r_off = await client.post("/v1/chat/completions", json=hot)
    assert r_off.headers["x-cache"] == "BYPASS"
    assert "x-cache-bypass-reason" not in r_off.headers
    settings.debug_headers = True
    r_on = await client.post("/v1/chat/completions", json=hot)
    assert r_on.headers["x-cache-bypass-reason"] == "temperature"


@pytest.mark.parametrize("verifier", [BrokenVerifier()])
async def test_cache_error_bypass_reason_with_debug(client, upstream, settings):
    settings.debug_headers = True
    upstream.post("/chat/completions").respond(200, json=RESPONSE)
    await client.post("/v1/chat/completions", json=req(Q))
    r2 = await client.post("/v1/chat/completions", json=req(G))
    assert r2.headers["x-cache-bypass-reason"] == "cache-error"
