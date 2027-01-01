"""The two-request ``call-id-roundtrip`` scenario, against the mock in conftest.py (no real endpoint)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from canitoolcall.probe import BUILTIN_SCENARIOS, EQUIVALENCE_CHECK, ProbeOutcome, ProbeReport, probe

from .conftest import FOLLOWUP, GOOD_ANSWERS, Canned, MockOpenAI

SID = "call-id-roundtrip"
SCENARIO = [s for s in BUILTIN_SCENARIOS if s.id == SID]
SECRET = "sk-test-DO-NOT-LEAK-0123456789"
APIS = pytest.mark.parametrize("api", ["chat", "responses"])


def rows(report: ProbeReport) -> dict[tuple[bool, str], ProbeOutcome]:
    return {(o.stream, o.check): o for o in report.outcomes}


def followups(mock: MockOpenAI) -> list[dict[str, Any]]:
    first = SCENARIO[0].request_body("m", stream=False)["messages"]
    return [b for _, b in mock.requests if len(b.get("messages") or b.get("input") or ()) > len(first)]


def returned(body: dict[str, Any]) -> tuple[list[str], list[tuple[str, str]]]:
    """(ids of the calls replayed, (id, output) of the results) in a follow-up body, either API."""
    if "messages" in body:
        calls = [tc["id"] for m in body["messages"] if m["role"] == "assistant" for tc in m["tool_calls"]]
        outputs = [(m["tool_call_id"], m["content"]) for m in body["messages"] if m["role"] == "tool"]
    else:
        calls = [i["call_id"] for i in body["input"] if i.get("type") == "function_call"]
        outputs = [(i["call_id"], i["output"]) for i in body["input"] if i.get("type") == "function_call_output"]
    return calls, outputs


@APIS
def test_results_go_back_under_the_ids_the_server_returned(mock_openai: MockOpenAI, api: str) -> None:
    ids = ("srv-7f3a", "srv-c21e")
    # Tokyo first: each result must follow its city, not the call position.
    first = Canned(
        tool_calls=(("get_weather", json.dumps({"city": "Tokyo"})), ("get_weather", json.dumps({"city": "paris, FR"}))),
        call_ids=ids,
    )

    def strict(sid: str, stream: bool, body: dict[str, Any]) -> Canned:
        if sid == SID:
            return first
        # Like a server that validates tool results against its own call IDs.
        calls, outputs = returned(body)
        if calls != list(ids) or [cid for cid, _ in outputs] != list(ids):
            return Canned(status=400, error_body='{"error": {"message": "unknown tool_call_id"}}')
        return GOOD_ANSWERS[sid]

    mock_openai.responder = strict
    report = probe(mock_openai.base_url, "m", scenarios=SCENARIO, apis=(api,), timeout_s=10)

    assert [(o.check, o.stream, o.status) for o in report.outcomes] == [
        ("scenario", False, "pass"),
        ("scenario", True, "pass"),
        (EQUIVALENCE_CHECK, True, "pass"),
    ]
    assert "2 unique call ids; follow-up: content" in (report.outcomes[0].detail or "")
    # Two requests per mode, and the observed result is the first (call) turn.
    assert len(mock_openai.requests) == 4
    assert [c.name for c in report.outcomes[0].observed.tool_calls] == ["get_weather"] * 2  # type: ignore[union-attr]
    assert sorted(b["stream"] for b in followups(mock_openai)) == [False, True]
    for body in followups(mock_openai):
        _, outputs = returned(body)
        # Fixed scripted strings, never anything derived from running the requested tool.
        assert outputs == [
            ("srv-7f3a", '{"temp_c": 24, "sky": "light rain"}'),
            ("srv-c21e", '{"temp_c": 18, "sky": "clear"}'),
        ]


@APIS
@pytest.mark.parametrize("stream", [False, True])
def test_duplicate_ids_fail_without_a_follow_up(mock_openai: MockOpenAI, api: str, stream: bool) -> None:
    mock_openai.override(SID, stream=stream, call_ids=("call_0", "call_0"))
    report = probe(mock_openai.base_url, "m", scenarios=SCENARIO, apis=(api,), timeout_s=10)
    bad, good = rows(report)[(stream, "scenario")], rows(report)[(not stream, "scenario")]
    assert bad.status == "fail" and good.status == "pass"
    assert "duplicate call ids: 1 distinct among 2 calls; follow-up not sent" in (bad.detail or "")
    assert rows(report)[(True, EQUIVALENCE_CHECK)].status == "pass"  # same call shapes
    assert len(followups(mock_openai)) == 1  # only the good mode sent one


@APIS
@pytest.mark.parametrize("stream", [False, True])
def test_missing_ids_fail_without_a_follow_up(mock_openai: MockOpenAI, api: str, stream: bool) -> None:
    mock_openai.override(SID, stream=stream, omit_id=True)
    report = probe(mock_openai.base_url, "m", scenarios=SCENARIO, apis=(api,), timeout_s=10)
    bad = rows(report)[(stream, "scenario")]
    assert bad.status == "fail" and (bad.detail or "").endswith("follow-up not sent")
    # Chat only warns about a missing id elsewhere; the Responses API already fails it.
    assert ("no id to send the result back under" if api == "chat" else "no call_id") in (bad.detail or "")
    assert len(followups(mock_openai)) == 1


@APIS
def test_a_failing_first_reply_sends_no_follow_up(mock_openai: MockOpenAI, api: str) -> None:
    mock_openai.override(SID, tool_calls=(("get_weather", json.dumps({"city": "Paris"})),))
    report = probe(mock_openai.base_url, "m", scenarios=SCENARIO, apis=(api,), timeout_s=10)
    o = rows(report)[(False, "scenario")]
    assert o.status == "fail" and o.detail is not None
    assert o.detail.startswith("expected exactly 2 tool call(s)") and o.detail.endswith("follow-up not sent")
    assert followups(mock_openai) == []


@APIS
def test_a_rejected_follow_up_is_an_error(mock_openai: MockOpenAI, api: str) -> None:
    mock_openai.override(SID + FOLLOWUP, status=400, error_body='{"error": {"message": "bad tool_call_id"}}')
    report = probe(mock_openai.base_url, "m", scenarios=SCENARIO, apis=(api,), timeout_s=10)
    for stream in (False, True):
        o = rows(report)[(stream, "scenario")]
        assert o.status == "error" and o.observed is None
        assert (o.detail or "").startswith("follow-up with the received call ids failed: HTTP 400")
        assert "bad tool_call_id" in (o.detail or "")
    assert rows(report)[(True, EQUIVALENCE_CHECK)].status == "skip"
    assert len(followups(mock_openai)) == 2


@APIS
def test_follow_up_reply_is_judged(mock_openai: MockOpenAI, api: str) -> None:
    mock_openai.override(
        SID + FOLLOWUP, stream=True, content=None, tool_calls=(("get_weather", json.dumps({"city": "Paris"})),)
    )
    report = probe(mock_openai.base_url, "m", scenarios=SCENARIO, apis=(api,), timeout_s=10)
    assert rows(report)[(False, "scenario")].status == "pass"
    o = rows(report)[(True, "scenario")]
    assert o.status == "fail"
    assert (o.detail or "").startswith("follow-up: expected no tool call, got ['get_weather']")
    # The comparison judges the first turns, which agree.
    assert rows(report)[(True, EQUIVALENCE_CHECK)].status == "pass"


def test_follow_up_warnings_are_labelled(mock_openai: MockOpenAI) -> None:
    mock_openai.override(SID + FOLLOWUP, content="ok", reasoning="maybe <tool_call> again")
    report = probe(mock_openai.base_url, "m", scenarios=SCENARIO, stream_modes=(False,), timeout_s=10)
    o = report.outcomes[0]
    assert o.status == "pass"
    assert o.warnings and all(w.startswith("follow-up: ") for w in o.warnings)


def test_key_is_redacted_from_a_rejected_follow_up(mock_openai: MockOpenAI) -> None:
    mock_openai.override(SID + FOLLOWUP, status=401, error_body=json.dumps({"error": f"bad key {SECRET}"}))
    report = probe(mock_openai.base_url, "m", api_key=SECRET, scenarios=SCENARIO, timeout_s=10)
    assert all(o.status != "pass" for o in report.outcomes if o.check == "scenario")
    assert SECRET not in json.dumps(report.to_dict())
    # The key went to the server in both requests of each mode.
    assert [h.get("Authorization") for h, _ in mock_openai.requests] == [f"Bearer {SECRET}"] * 4
