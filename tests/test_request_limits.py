import asyncio

from api.request_limits import MAX_BODY, RequestLimits


def test_chunked_body_is_bounded_before_dispatch():
    messages = iter([
        {"type": "http.request", "body": b"x" * MAX_BODY, "more_body": True},
        {"type": "http.request", "body": b"x", "more_body": True},
    ])
    responses = []

    async def receive():
        return next(messages)

    async def send(message):
        responses.append(message)

    async def never_called(*args):
        raise AssertionError("Oversized body reached the handler")

    scope = {"type": "http", "path": "/simulate", "method": "POST", "headers": []}
    asyncio.run(RequestLimits(never_called)(scope, receive, send))
    assert responses[0]["status"] == 413


def test_network_principal_and_optimization_quotas(monkeypatch):
    monkeypatch.setattr("api.request_limits.monotonic", lambda: 0)
    guard = RequestLimits(None)
    for _ in range(5):
        assert guard._admit("host", "source", True)
    assert not guard._admit("other", "source", True)
    for _ in range(25):
        assert guard._admit("host", "source", False)
    assert not guard._admit("other", "source", False)
    for _ in range(30):
        assert guard._admit("host", None, False)
    assert not guard._admit("host", None, False)
    monkeypatch.setattr("api.request_limits.monotonic", lambda: 61)
    assert guard._admit("host", "source", True)
