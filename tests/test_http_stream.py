import json

import httpx
import pytest

from mineru_vl_utils.vlm_client.base_client import HttpResponseError, RequestError, ServerError
from mineru_vl_utils.vlm_client.http_client import HttpVlmClient


def stream_client(monkeypatch, *lines, status=200, allow_truncated=False):
    def respond(request):
        assert json.loads(request.content)["stream"] is True
        body = "\n\n".join(lines).encode()
        return httpx.Response(status, stream=httpx.ByteStream(body))

    monkeypatch.setattr(HttpVlmClient, "_new_client", lambda self: httpx.Client(transport=httpx.MockTransport(respond)))
    return HttpVlmClient(
        server_url="http://test",
        model_name="test",
        skip_model_name_checking=True,
        allow_truncated_content=allow_truncated,
    )


def test_stream_keeps_http_status_and_body(monkeypatch):
    client = stream_client(monkeypatch, "busy", status=503)
    with pytest.raises(HttpResponseError, match="busy") as exc:
        list(client.stream_predict(None))
    assert exc.value.status_code == 503


@pytest.mark.parametrize("error", ['{"object":"error","message":"busy"}', '{"error":{"message":"busy"}}'])
def test_stream_surfaces_error_after_first_token(monkeypatch, error):
    client = stream_client(monkeypatch, 'data: {"choices":[{"delta":{"content":"a"}}]}', f"data: {error}")
    chunks = iter(client.stream_predict(None))
    assert next(chunks) == "a"
    with pytest.raises(ServerError, match="busy"):
        next(chunks)


def test_stream_respects_truncation_setting(monkeypatch):
    line = 'data: {"choices":[{"delta":{"content":"last"},"finish_reason":"length"}]}'
    with pytest.raises(RequestError, match="truncated"):
        list(stream_client(monkeypatch, line).stream_predict(None))
    assert list(stream_client(monkeypatch, line, allow_truncated=True).stream_predict(None)) == ["last"]


def test_stream_skips_null_and_usage_deltas_and_stops_at_done(monkeypatch):
    client = stream_client(
        monkeypatch,
        ": keep-alive",
        'data: {"choices":[{"delta":{"content":null}}]}',
        'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
        'data: {"choices":[],"usage":{"completion_tokens":1}}',
        "data: [DONE]",
        'data: {"error":{"message":"not reached"}}',
    )
    assert list(client.stream_predict(None)) == ["ok"]
