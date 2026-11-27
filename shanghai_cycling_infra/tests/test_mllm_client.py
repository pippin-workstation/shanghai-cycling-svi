import asyncio
import json

import httpx
import pytest

from svipipe.mllm.client import MLLMClient, MLLMError, extract_json, image_data_url, pair_messages


def _reply(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1500, "completion_tokens": 40}}


def _client(handler, **kw):
    return MLLMClient("http://mock/v1", "qwen-vl", transport=httpx.MockTransport(handler),
                      max_retries=2, **kw)


def test_chat_sends_two_images_and_parses_usage():
    seen = {}

    def handler(request: httpx.Request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen-vl"}]})
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_reply('{"winner": "B", "reason": "wider lane"}'))

    async def go():
        async with _client(handler) as c:
            models = await c.list_models()
            msgs = pair_messages("Which is safer?", image_data_url(b"aa"), image_data_url(b"bb"), "sys")
            return models, await c.chat(msgs, max_tokens=50, seed=7)

    models, res = asyncio.run(go())
    assert models == ["qwen-vl"]
    assert extract_json(res.text)["winner"] == "B"
    assert res.prompt_tokens == 1500 and res.attempts == 1
    images = [p for p in seen["body"]["messages"][1]["content"] if p["type"] == "image_url"]
    assert len(images) == 2 and images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert seen["body"]["seed"] == 7 and seen["body"]["model"] == "qwen-vl"


def test_retries_on_server_errors(monkeypatch):
    calls = {"n": 0}

    async def no_sleep(_):
        return None
    monkeypatch.setattr(asyncio, "sleep", no_sleep)

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json=_reply('{"winner": "A"}'))

    async def go():
        async with _client(handler) as c:
            return await c.chat([{"role": "user", "content": "hi"}])

    res = asyncio.run(go())
    assert res.attempts == 3 and calls["n"] == 3


def test_bad_request_fails_fast():
    def handler(request):
        return httpx.Response(400, text="too many images")

    async def go():
        async with _client(handler) as c:
            return await c.chat([{"role": "user", "content": "hi"}])

    with pytest.raises(MLLMError, match="400"):
        asyncio.run(go())


@pytest.mark.parametrize("text,winner", [
    ('{"winner": "A", "reason": "x"}', "A"),
    ('Sure!\n```json\n{"winner": "B"}\n```', "B"),
    ('I prefer B. {"winner": "B", "reason": "trees"} Hope this helps.', "B"),
    ('{"winner": "A"} and then {"note": 1}', "A"),
])
def test_extract_json(text, winner):
    assert extract_json(text)["winner"] == winner


def test_extract_json_none():
    assert extract_json("no json here") is None
