"""Tests for the hn-tech-digest workflow: helpers, activity logic and email payloads.

All tests are offline: HTTP goes through the patched `send` of tests/support/http_clients.py,
the model call is faked, and the connector payload builders are pure functions.
"""

import json
from typing import Any

import httpx
import pytest
from support.http_clients import patch_http_send
from worker.workflows import hn_tech_digest as digest_module
from worker.workflows.hn_tech_digest import (
    Audio,
    DigestInput,
    HnTechDigestWorkflow,
    Selection,
    Story,
    Verdict,
    _find_drive_link,
    _pick_from_address,
    _pick_sender_address,
    _tool_json,
    build_send_email_arguments,
    fetch_hn_stories,
    select_tech_stories,
)


def _mcp_envelope(payload: Any) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def test_tool_json_unwraps_mcp_envelope() -> None:
    assert _tool_json(_mcp_envelope({"a": 1})) == {"a": 1}


def test_tool_json_returns_plain_values() -> None:
    assert _tool_json({"already": "parsed"}) == {"already": "parsed"}
    assert _tool_json("not json") == "not json"


def test_pick_from_address_reads_gmail_from_header() -> None:
    thread = {
        "messages": [
            {
                "payload": {
                    "headers": [
                        {"name": "From", "value": "Gábor <gabor@example.com>"},
                        {"name": "To", "value": "someone@else.example"},
                    ]
                }
            }
        ]
    }
    assert _pick_from_address(thread) == "gabor@example.com"


def test_pick_from_address_reads_from_like_keys() -> None:
    assert _pick_from_address({"from": "gabor@example.com", "to": "x@y.example"}) == "gabor@example.com"
    assert _pick_from_address({"to": "x@y.example"}) is None


def test_pick_sender_address_reads_normalized_sender_field() -> None:
    parsed = {
        "threads": [
            {"id": "t1", "messages": [{"id": "m1", "sender": "gcsikos70@gmail.com", "snippet": "hi"}]},
            {"id": "t2", "messages": [{"id": "m2", "sender": "Gábor <gcsikos70@gmail.com>"}]},
        ]
    }
    assert _pick_sender_address(parsed) == "gcsikos70@gmail.com"


def test_pick_sender_address_ignores_message_ids() -> None:
    parsed = {"threads": [{"id": "t1", "messages": [{"id": "m1", "toRecipients": ["x@y.example"]}]}]}
    assert _pick_sender_address(parsed) is None


def test_pick_sender_address_falls_back_to_from_headers() -> None:
    thread = {"messages": [{"payload": {"headers": [{"name": "From", "value": "gabor@example.com"}]}}]}
    assert _pick_sender_address(thread) == "gabor@example.com"


def test_find_drive_link_prefers_web_view_link() -> None:
    parsed = {"file": {"id": "abc", "webViewLink": "https://drive.google.com/file/d/abc/view"}}
    assert _find_drive_link(parsed) == "https://drive.google.com/file/d/abc/view"


def test_find_drive_link_falls_back_to_file_id() -> None:
    assert _find_drive_link({"id": "abc"}) == "https://drive.google.com/file/d/abc/view"
    assert _find_drive_link({"nothing": "here"}) is None


async def _hn_send(*args: Any, **kwargs: Any) -> httpx.Response:
    request = next(a for a in args if isinstance(a, httpx.Request))
    path = request.url.path
    if path.endswith("topstories.json"):
        return httpx.Response(200, json=[101, 102, 103], request=request)
    item_id = int(path.rstrip("/").split("/")[-1].split(".")[0])
    items = {
        101: {"id": 101, "type": "story", "title": "Acme raises Series B", "url": "https://acme.example/blog/post", "score": 320, "by": "alice", "descendants": 84},
        102: {"id": 102, "type": "story", "title": "My weekend hiking photos", "url": "https://blog.example.me/hiking", "score": 210, "by": "bob", "descendants": 40},
        103: {"id": 103, "type": "ask", "title": "Ask HN: How do you take notes?", "score": 95, "by": "carol", "descendants": 120},
    }
    return httpx.Response(200, json=items[item_id], request=request)


async def test_fetch_hn_stories_parses_front_page(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_http_send(monkeypatch, _hn_send)
    stories = await fetch_hn_stories(3)
    assert [s.id for s in stories] == [101, 102, 103]
    assert stories[0].domain == "acme.example"
    assert stories[0].kind == "story"
    assert stories[2].kind == "ask"
    assert stories[2].url is None


async def test_select_tech_stories_keeps_only_kept_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_parse(model_class: type, request: Any) -> Selection:
        return Selection(
            verdicts=[
                Verdict(id=101, keep=True, reason="company funding news"),
                Verdict(id=102, keep=False, reason="personal blog"),
                Verdict(id=999, keep=True, reason="unknown id"),
            ]
        )

    monkeypatch.setattr(digest_module, "chat_parse_to_model", fake_parse)
    stories = [
        Story(id=101, title="Acme raises Series B", score=100),
        Story(id=102, title="My weekend hiking photos", score=300),
    ]
    chosen = await select_tech_stories(stories, max_stories=10)
    assert [s.id for s in chosen] == [101]


async def test_select_tech_stories_orders_by_score(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_parse(model_class: type, request: Any) -> Selection:
        return Selection(
            verdicts=[
                Verdict(id=101, keep=True, reason="tech"),
                Verdict(id=102, keep=True, reason="tech"),
            ]
        )

    monkeypatch.setattr(digest_module, "chat_parse_to_model", fake_parse)
    stories = [
        Story(id=101, title="Low score", score=10),
        Story(id=102, title="High score", score=500),
    ]
    chosen = await select_tech_stories(stories, max_stories=10)
    assert [s.id for s in chosen] == [102, 101]


async def test_select_tech_stories_deterministically_drops_show_and_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_parse(model_class: type, request: Any) -> Selection:
        # The model never sees the excluded stories; keep everything it is shown.
        return Selection(verdicts=[Verdict(id=101, keep=True, reason="tech")])

    monkeypatch.setattr(digest_module, "chat_parse_to_model", fake_parse)
    stories = [
        Story(id=101, title="Acme raises Series B", kind="story"),
        Story(id=102, title="Show HN: My cool project", kind="story"),
        Story(id=103, title="Ask HN: How do you take notes?", kind="ask"),
        Story(id=104, title="My weekend hiking photos", kind="show"),
    ]
    chosen = await select_tech_stories(stories, max_stories=10)
    assert [s.id for s in chosen] == [101]


async def test_select_tech_stories_rejects_empty_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_parse(model_class: type, request: Any) -> Selection:
        return Selection(verdicts=[Verdict(id=101, keep=False, reason="personal blog")])

    monkeypatch.setattr(digest_module, "chat_parse_to_model", fake_parse)
    with pytest.raises(Exception):
        await select_tech_stories([Story(id=101, title="Acme raises Series B")], max_stories=10)


def test_build_send_email_arguments_attaches_mp3() -> None:
    arguments = build_send_email_arguments(
        "gabor@example.com",
        "HN tech hírek",
        "plain body",
        "<p>html body</p>",
        Audio(base64_mp3="QUJD", size_bytes=3),
        "2026-01-01",
    )
    assert arguments["to"] == ["gabor@example.com"]
    assert arguments["attachments"] == [
        {"content": "QUJD", "filename": "hn-tech-digest-2026-01-01.mp3", "mimeType": "audio/mpeg"}
    ]
    assert arguments["body"] == "plain body"


def test_build_send_email_arguments_links_drive_url_when_no_attachment() -> None:
    arguments = build_send_email_arguments(
        "gabor@example.com",
        "HN tech hírek",
        "plain body",
        "<p>html body</p>",
        Audio(drive_url="https://drive.google.com/file/d/abc/view", size_bytes=10_000_000),
        "2026-01-01",
    )
    assert arguments["attachments"] is None
    assert "https://drive.google.com/file/d/abc/view" in arguments["body"]
    assert "https://drive.google.com/file/d/abc/view" in arguments["htmlBody"]


def test_workflow_is_discoverable_and_obo() -> None:
    import mistralai.workflows as workflows

    discovered = workflows.discover_all_workflows_in_package("worker.workflows")
    names = [workflows.get_workflow_definition(wf).name for wf in discovered]
    assert "hn-tech-digest" in names
    definition = workflows.get_workflow_definition(HnTechDigestWorkflow)
    assert definition.on_behalf_of is True


def test_input_defaults() -> None:
    input_ = DigestInput()
    assert input_.max_stories == 10
    assert input_.dry_run is False
    assert input_.recipient_email is None
