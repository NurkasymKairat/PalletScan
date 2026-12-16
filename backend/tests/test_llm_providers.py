"""LLM provider tests with mocked SDK clients (no network, SDKs not required)."""

import json
from types import SimpleNamespace

import pytest

from app import agent, llm, pricing
from app.llm import AnthropicProvider, OpenAIProvider

from .conftest import dets

LISTING = "Продам евро поддоны 20 шт, 2500 тг/шт, Алматы"


# ---------------------------------------------------------------- fakes


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        # Snapshot messages: providers mutate the list between calls.
        snap = dict(kwargs)
        if "messages" in snap:
            snap["messages"] = list(snap["messages"])
        self.calls.append(snap)
        return self.responses.pop(0)


def fake_openai(responses):
    rec = Recorder(responses)
    return SimpleNamespace(chat=SimpleNamespace(completions=rec)), rec


def oa_msg(content=None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def oa_call(id_, name, args):
    return SimpleNamespace(id=id_, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def fake_anthropic(responses):
    beta = Recorder(responses)
    plain = Recorder(responses)
    client = SimpleNamespace(beta=SimpleNamespace(messages=beta), messages=plain)
    return client, beta, plain


def an_resp(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id_, name, input_):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)


FIELDS = {"claimed_quantity": 20, "city": "Almaty", "seller_price": None, "unit_price": 2500, "currency": "KZT"}


# ---------------------------------------------------------------- provider selection


def test_get_provider_selection(monkeypatch):
    assert llm.get_provider() is None  # default openai, but no key
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert isinstance(llm.get_provider(), OpenAIProvider)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert llm.get_provider() is None  # no anthropic key
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    p = llm.get_provider()
    assert isinstance(p, AnthropicProvider) and p.model == "claude-opus-5-5"
    monkeypatch.setenv("LLM_PROVIDER", "none")
    assert llm.get_provider() is None


# ---------------------------------------------------------------- OpenAI


def test_openai_extract_listing_structured_output(monkeypatch):
    client, rec = fake_openai([oa_msg(content=json.dumps(FIELDS))])
    monkeypatch.setattr(llm, "get_provider", lambda: OpenAIProvider(client=client, model="m"))
    lst = llm.extract_listing(LISTING)
    assert lst.seller_price == 50000 and lst.claimed_quantity == 20 and lst.city == "Almaty"
    rf = rec.calls[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True


def test_openai_extract_listing_falls_back_to_regex_on_error(monkeypatch):
    class Boom:
        def complete_json(self, *a, **k):
            raise RuntimeError("network down")

    monkeypatch.setattr(llm, "get_provider", lambda: Boom())
    assert llm.extract_listing(LISTING).seller_price == 50000


def test_openai_tool_loop(monkeypatch):
    client, rec = fake_openai(
        [
            oa_msg(tool_calls=[oa_call("c1", "extract_listing_fields", FIELDS)]),
            oa_msg(tool_calls=[oa_call("c2", "calculate_price", {})]),
            oa_msg(content="Suggested price is 1 000 000 KZT. Looks great!"),
        ]
    )
    monkeypatch.setattr(llm, "get_provider", lambda: OpenAIProvider(client=client, model="m"))
    d = dets({("euro", "grade_1"): 10, ("standard", "grade_2"): 5})
    listing, result, explanation = agent.analyze_lot(d, LISTING)

    expected = pricing.price_lot(d, listing)
    assert listing.seller_price == 50000 and listing.claimed_quantity == 20
    assert result == expected  # numbers from deterministic code, not LLM text
    assert result.suggested_price != 1_000_000
    assert explanation.startswith("Suggested price")

    assert len(rec.calls) == 3
    tools = rec.calls[0]["tools"]
    assert {t["function"]["name"] for t in tools} == {"extract_listing_fields", "calculate_price"}
    last_msgs = rec.calls[2]["messages"]
    tool_msgs = [m for m in last_msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    payload = json.loads(tool_msgs[1]["content"])
    assert payload["pricing"]["suggested_price"] == expected.suggested_price


def test_openai_invalid_tool_args_reported_as_error(monkeypatch):
    bad = SimpleNamespace(id="c1", function=SimpleNamespace(name="calculate_price", arguments="{not json"))
    client, rec = fake_openai([oa_msg(tool_calls=[bad]), oa_msg(content="ok")])
    p = OpenAIProvider(client=client, model="m")
    out = p.run_tools("s", "u", agent.TOOLS, lambda n, a: {"x": 1}, 4)
    assert out == "ok"
    assert "error" in rec.calls[1]["messages"][-1]["content"]


# ---------------------------------------------------------------- Anthropic


def test_anthropic_tool_loop_uses_fallback_beta(monkeypatch):
    thinking = SimpleNamespace(type="thinking", thinking="", signature="sig")
    client, beta, plain = fake_anthropic(
        [
            an_resp("tool_use", thinking, tool_use("t1", "extract_listing_fields", FIELDS)),
            an_resp("tool_use", tool_use("t2", "calculate_price", {})),
            an_resp("end_turn", text("The lot looks fairly priced.")),
        ]
    )
    monkeypatch.setattr(llm, "get_provider", lambda: AnthropicProvider(client=client))
    d = dets({("euro", "grade_2"): 20})
    listing, result, explanation = agent.analyze_lot(d, LISTING)

    assert explanation == "The lot looks fairly priced."
    assert result == pricing.price_lot(d, listing)
    assert plain.calls == []
    first = beta.calls[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["betas"] == ["server-side-fallback-2026-07-01"]
    assert first["fallbacks"] == "default"
    assert first["output_config"] == {"effort": "medium"}
    assert all(t["strict"] is True for t in first["tools"])
    assert "tool_choice" not in first
    # assistant content (incl. thinking block) is passed back unchanged
    second_msgs = beta.calls[1]["messages"]
    assert second_msgs[1]["content"][0] is thinking
    tr = second_msgs[2]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "t1"
    third_msgs = beta.calls[2]["messages"]
    payload = json.loads(third_msgs[-1]["content"][0]["content"])
    assert payload["pricing"]["seller_price"] == 50000


def test_anthropic_without_fallbacks_uses_plain_messages(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FALLBACKS", "")
    client, beta, plain = fake_anthropic([an_resp("end_turn", text("hi"))])
    p = AnthropicProvider(client=client)
    assert p.run_tools("s", "u", agent.TOOLS, lambda n, a: {}, 3) == "hi"
    assert beta.calls == [] and len(plain.calls) == 1
    assert "betas" not in plain.calls[0]


def test_anthropic_complete_json(monkeypatch):
    client, beta, _ = fake_anthropic([an_resp("end_turn", text(json.dumps(FIELDS)))])
    monkeypatch.setattr(llm, "get_provider", lambda: AnthropicProvider(client=client))
    lst = llm.extract_listing(LISTING)
    assert lst.seller_price == 50000
    fmt = beta.calls[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"] is llm.LISTING_FIELDS_SCHEMA


def test_anthropic_refusal_falls_back_to_offline(monkeypatch):
    client, _, _ = fake_anthropic([an_resp("refusal")])
    monkeypatch.setattr(llm, "get_provider", lambda: AnthropicProvider(client=client))
    d = dets({("euro", "grade_1"): 20})
    listing, result, explanation = agent.analyze_lot(d, LISTING)
    assert listing.seller_price == 50000  # regex
    assert "Detected 20 pallets" in explanation  # templated


def test_tool_error_is_reported_with_is_error(monkeypatch):
    client, beta, _ = fake_anthropic(
        [an_resp("tool_use", tool_use("t1", "nope", {})), an_resp("end_turn", text("done"))]
    )
    p = AnthropicProvider(client=client)

    def handler(name, args):
        raise ValueError("unknown tool")

    assert p.run_tools("s", "u", agent.TOOLS, handler, 3) == "done"
    result = beta.calls[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True


def test_model_skips_tools_numbers_still_deterministic(monkeypatch):
    client, _, _ = fake_anthropic([an_resp("end_turn", text("Cheap lot, buy it."))])
    monkeypatch.setattr(llm, "get_provider", lambda: AnthropicProvider(client=client))
    d = dets({("standard", "grade_1"): 5})
    listing, result, explanation = agent.analyze_lot(d, LISTING)
    assert listing.claimed_quantity == 20  # regex fallback for fields
    assert result == pricing.price_lot(d, listing)
    assert result.quantity_mismatch is True
    assert explanation == "Cheap lot, buy it."


def test_loop_limit(monkeypatch):
    client, _, _ = fake_anthropic([an_resp("tool_use", tool_use(f"t{i}", "calculate_price", {})) for i in range(3)])
    p = AnthropicProvider(client=client)
    with pytest.raises(llm.LLMError):
        p.run_tools("s", "u", agent.TOOLS, lambda n, a: {}, 3)


def test_none_provider_offline_analysis():
    d = dets({("euro", "grade_1"): 3})
    listing, result, explanation = agent.analyze_lot(d, None)
    assert listing is None
    assert result.verdict == "unknown"
    assert "Detected 3 pallets" in explanation
