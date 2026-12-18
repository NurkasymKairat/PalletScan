"""Provider code against the REAL openai / anthropic SDKs, with HTTP mocked by httpx.

Checks that requests serialize (parameter names, tool / JSON-schema formats,
passing response blocks back), that real SDK response types are parsed, and that
real SDK exceptions (401, 429, timeout, network) degrade to the offline path.
Skipped when the `llm` extra is not installed. No network access.
"""

from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")
openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")

try:  # newer anthropic SDKs ship their own fork of httpx
    import httpx2 as an_httpx  # noqa: E402
except ImportError:  # pragma: no cover
    an_httpx = httpx

from app import agent, llm  # noqa: E402
from app.llm import AnthropicProvider, OpenAIProvider  # noqa: E402

from .conftest import dets  # noqa: E402

LISTING = "Продам евро поддоны 20 шт, 2500 тг/шт, Алматы"
FIELDS = {"claimed_quantity": 20, "city": "Almaty", "seller_price": None, "unit_price": 2500, "currency": "KZT"}


class Server:
    """Scripted HTTP responses; records request JSON bodies."""

    def __init__(self, responses, http=httpx):
        self.http = http
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.paths: list[str] = []
        self.headers: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(str(request.url))
        self.headers.append(dict(request.headers))
        self.requests.append(json.loads(request.content or b"{}"))
        item = self.responses.pop(0)
        if isinstance(item, str):  # name of a transport exception class
            raise getattr(self.http, item)("simulated", request=request)
        status, body = item
        return self.http.Response(status, json=body, headers={"x-request-id": "req_test"})


def oa_client(server: Server):
    return openai.OpenAI(
        api_key="sk-test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(server))
    )


def an_client(server: Server):
    server.http = an_httpx
    return anthropic.Anthropic(
        api_key="sk-ant-test", max_retries=0, http_client=an_httpx.Client(transport=an_httpx.MockTransport(server))
    )


def oa_completion(message: dict, finish_reason: str = "stop") -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", **message}}],
    }


def oa_tool_call(id_: str, name: str, args) -> dict:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def an_message(stop_reason: str, *content: dict) -> tuple[int, dict]:
    return 200, {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": list(content), "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def an_error(status: int, type_: str) -> tuple[int, dict]:
    return status, {"type": "error", "error": {"type": type_, "message": "nope"}}


def oa_error(status: int, code: str) -> tuple[int, dict]:
    return status, {"error": {"message": "nope", "type": code, "code": code}}


def use(monkeypatch, provider):
    monkeypatch.setattr(llm, "get_provider", lambda: provider)


# ---------------------------------------------------------------- OpenAI


def test_openai_structured_output_request_shape(monkeypatch):
    server = Server([oa_completion({"content": json.dumps(FIELDS)})])
    use(monkeypatch, OpenAIProvider(client=oa_client(server), model="gpt-4.1-mini"))
    listing, used, err = llm.extract_listing_with_source(LISTING)
    assert (used, err) == ("openai", None)
    assert listing.seller_price == 50000
    req = server.requests[0]
    assert server.paths[0].endswith("/chat/completions")
    assert req["response_format"]["type"] == "json_schema"
    js = req["response_format"]["json_schema"]
    assert js["strict"] is True and js["name"] == "listing_fields"
    # Strict mode: every property required and no additional properties.
    assert set(js["schema"]["required"]) == set(js["schema"]["properties"])
    assert js["schema"]["additionalProperties"] is False


def test_openai_agent_full_loop_with_real_types(monkeypatch):
    server = Server([
        oa_completion({"content": None, "tool_calls": [oa_tool_call("call_1", "extract_listing_fields", FIELDS)]},
                      "tool_calls"),
        oa_completion({"content": None, "tool_calls": [oa_tool_call("call_2", "calculate_price", {})]},
                      "tool_calls"),
        oa_completion({"content": "Fair lot."}),
    ])
    use(monkeypatch, OpenAIProvider(client=oa_client(server), model="gpt-4.1-mini"))
    res = agent.run_analysis(dets({("euro", "grade_1"): 20}), LISTING)
    assert res.llm_provider == "openai" and res.llm_error is None
    assert res.explanation == "Fair lot."
    assert res.listing.seller_price == 50000
    first = server.requests[0]
    assert first["parallel_tool_calls"] is False
    assert first["tool_choice"] == "auto"
    fn = first["tools"][0]["function"]
    assert first["tools"][0]["type"] == "function" and fn["strict"] is True
    assert fn["parameters"]["additionalProperties"] is False
    third = server.requests[2]["messages"]
    assert third[2]["role"] == "assistant" and third[2]["tool_calls"][0]["id"] == "call_1"
    assert third[3] == {"role": "tool", "tool_call_id": "call_1", "content": third[3]["content"]}
    assert json.loads(third[5]["content"])["pricing"]["seller_price"] == 50000


def test_openai_last_step_forbids_tools(monkeypatch):
    calls = [oa_completion({"content": None, "tool_calls": [oa_tool_call(f"c{i}", "calculate_price", {})]},
                           "tool_calls") for i in range(2)]
    server = Server(calls + [oa_completion({"content": "Done."})])
    p = OpenAIProvider(client=oa_client(server), model="m")
    assert p.run_tools("s", "u", agent.TOOLS, lambda n, a: {}, 3) == "Done."
    assert [r["tool_choice"] for r in server.requests] == ["auto", "auto", "none"]


def test_openai_malformed_tool_args_then_answer(monkeypatch):
    server = Server([
        oa_completion({"content": None, "tool_calls": [oa_tool_call("c1", "extract_listing_fields", "{oops")]},
                      "tool_calls"),
        oa_completion({"content": "ok"}),
    ])
    p = OpenAIProvider(client=oa_client(server), model="m")
    assert p.run_tools("s", "u", agent.TOOLS, lambda n, a: {}, 4) == "ok"
    assert "invalid JSON" in server.requests[1]["messages"][-1]["content"]


def test_openai_retries_without_parallel_tool_calls_if_rejected():
    server = Server([
        (400, {"error": {"message": "Unsupported parameter: 'parallel_tool_calls'", "type": "invalid_request_error",
                         "param": "parallel_tool_calls", "code": "unsupported_parameter"}}),
        oa_completion({"content": "fine"}),
    ])
    p = OpenAIProvider(client=oa_client(server), model="o-something")
    assert p.run_tools("s", "u", agent.TOOLS, lambda n, a: {}, 3) == "fine"
    assert "parallel_tool_calls" not in server.requests[1]


@pytest.mark.parametrize(
    "response, reason",
    [
        (oa_error(401, "invalid_api_key"), "authentication failed"),
        (oa_error(429, "rate_limit_exceeded"), "rate limited"),
        (oa_error(404, "model_not_found"), "model not found"),
        (oa_error(500, "server_error"), "server error"),
        ("ConnectError", "network error"),
        ("ReadTimeout", "timed out"),
        (oa_completion({"content": None, "refusal": "I can't help."}), "refused"),
        (oa_completion({"content": "{\"claimed_quantity\": 2"}, "length"), "truncated"),
        (oa_completion({"content": "not json"}), "not valid JSON"),
    ],
)
def test_openai_failures_degrade_to_regex(monkeypatch, response, reason):
    server = Server([response])
    use(monkeypatch, OpenAIProvider(client=oa_client(server), model="m"))
    listing, used, err = llm.extract_listing_with_source(LISTING)
    assert used == "none" and reason in err
    assert listing.seller_price == 50000  # regex fallback


def test_openai_agent_wrong_key_reports_none_and_note(monkeypatch):
    server = Server([oa_error(401, "invalid_api_key")])
    use(monkeypatch, OpenAIProvider(client=oa_client(server), model="m"))
    res = agent.run_analysis(dets({("euro", "grade_1"): 20}), LISTING)
    assert res.llm_provider == "none"
    assert "authentication failed" in res.llm_error
    assert any("LLM (openai) unavailable" in n for n in res.pricing.notes)
    assert res.listing.seller_price == 50000


# ---------------------------------------------------------------- Anthropic


def test_anthropic_agent_full_loop_with_real_types(monkeypatch):
    server = Server([
        an_message("tool_use",
                   {"type": "thinking", "thinking": "", "signature": "sig"},
                   {"type": "tool_use", "id": "toolu_1", "name": "extract_listing_fields", "input": FIELDS}),
        an_message("tool_use", {"type": "tool_use", "id": "toolu_2", "name": "calculate_price", "input": {}}),
        an_message("end_turn", {"type": "text", "text": "Looks fair."}),
    ])
    use(monkeypatch, AnthropicProvider(client=an_client(server)))
    res = agent.run_analysis(dets({("euro", "grade_2"): 20}), LISTING)
    assert res.llm_provider == "anthropic" and res.explanation == "Looks fair."
    assert server.paths[0].split("?")[0].endswith("/v1/messages")
    assert "server-side-fallback-2026-07-01" in server.headers[0].get("anthropic-beta", "")
    first = server.requests[0]
    assert first["model"] == "claude-opus-5-5" and first["max_tokens"] > 0
    assert first["fallbacks"] == "default"
    assert first["output_config"] == {"effort": "medium"}
    assert first["tools"][0]["input_schema"]["additionalProperties"] is False
    assert first["tools"][0]["strict"] is True
    second = server.requests[1]["messages"]
    # Thinking block passed back unchanged, then the tool result.
    assert second[1]["content"][0]["type"] == "thinking" and second[1]["content"][0]["signature"] == "sig"
    assert second[2]["content"][0] == {
        "type": "tool_result", "tool_use_id": "toolu_1", "content": second[2]["content"][0]["content"]
    }


def test_anthropic_structured_output_and_last_step(monkeypatch):
    server = Server([an_message("end_turn", {"type": "text", "text": json.dumps(FIELDS)})])
    use(monkeypatch, AnthropicProvider(client=an_client(server)))
    listing, used, _ = llm.extract_listing_with_source(LISTING)
    assert used == "anthropic" and listing.seller_price == 50000
    fmt = server.requests[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False

    server = Server([an_message("end_turn", {"type": "text", "text": "x"})])
    p = AnthropicProvider(client=an_client(server))
    p.run_tools("s", "u", agent.TOOLS, lambda n, a: {}, 1)
    assert server.requests[0]["tool_choice"] == {"type": "none"}


@pytest.mark.parametrize(
    "response, reason",
    [
        (an_error(401, "authentication_error"), "authentication failed"),
        (an_error(429, "rate_limit_error"), "rate limited"),
        (an_error(529, "overloaded_error"), "server error"),
        ("ReadTimeout", "timed out"),
        (an_message("refusal"), "refused"),
        (an_message("max_tokens", {"type": "text", "text": "{"}), "truncated"),
    ],
)
def test_anthropic_failures_degrade(monkeypatch, response, reason):
    server = Server([response])
    use(monkeypatch, AnthropicProvider(client=an_client(server)))
    res = agent.run_analysis(dets({("euro", "grade_1"): 20}), LISTING)
    assert res.llm_provider == "none" and reason in res.llm_error
    assert res.listing.seller_price == 50000


def test_outage_starts_cooldown_then_skips_provider(monkeypatch):
    server = Server([oa_error(401, "invalid_api_key")])  # only one response scripted
    use(monkeypatch, OpenAIProvider(client=oa_client(server), model="m"))
    first = agent.run_analysis(dets({("euro", "grade_1"): 20}), LISTING)
    assert first.llm_provider == "none" and "authentication failed" in first.llm_error
    second = agent.run_analysis(dets({("euro", "grade_1"): 20}), LISTING)  # no HTTP call
    assert second.llm_provider == "none" and second.llm_error.startswith("skipped for")
    assert len(server.requests) == 1
    _, used, err = llm.extract_listing_with_source(LISTING)
    assert used == "none" and err.startswith("skipped for")


def test_malformed_output_does_not_start_cooldown(monkeypatch):
    server = Server([oa_completion({"content": "not json"}), oa_completion({"content": json.dumps(FIELDS)})])
    use(monkeypatch, OpenAIProvider(client=oa_client(server), model="m"))
    assert llm.extract_listing_with_source(LISTING)[1] == "none"
    assert llm.extract_listing_with_source(LISTING)[1] == "openai"


def test_cooldown_disabled_with_zero(monkeypatch):
    monkeypatch.setenv("LLM_COOLDOWN", "0")
    server = Server([oa_error(401, "invalid_api_key"), oa_error(401, "invalid_api_key")])
    use(monkeypatch, OpenAIProvider(client=oa_client(server), model="m"))
    llm.extract_listing_with_source(LISTING)
    llm.extract_listing_with_source(LISTING)
    assert len(server.requests) == 2
