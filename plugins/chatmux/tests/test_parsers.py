"""Parser tests.

Fixtures in tests/fixtures are raw chunks recorded from live, anonymous sessions (Dec 2026) with
the text the full pipeline produced. Each is replayed as recorded and re-split into tiny pieces,
so a parser that depends on chunk boundaries fails.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chatmux.providers import get_provider
from chatmux.providers.chatgpt import ChatGPTParser, _unescape_fallback
from chatmux.providers.claude import ClaudeParser
from chatmux.providers.deepseek import DeepSeekParser
from chatmux.providers.qwen import QwenParser
from chatmux.streams import PatchDoc, SSEReader, WebChannelReader, iter_sse_json, pb_parse, pb_str

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.json"))


def _run(parser, chunks):
    for c in chunks:
        parser.feed(c)
    parser.finish()
    return parser


def _resplit(chunks, size):
    blob = "".join(chunks)
    return [blob[i:i + size] for i in range(0, len(blob), size)]


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
@pytest.mark.parametrize("split", [None, 7, 333])
def test_recorded_stream(path, split):
    fx = json.loads(path.read_text(encoding="utf-8"))
    chunks = fx["chunks"] if split is None else _resplit(fx["chunks"], split)
    parser = _run(get_provider(fx["provider"]).make_parser(), chunks)
    text, _ = parser.snapshot()
    assert text == fx["text"]
    assert parser.error is None
    if fx.get("conversation_id") and parser.conversation_id:
        assert parser.conversation_id == fx["conversation_id"]
    if fx.get("source_urls"):
        assert {s["url"] for s in parser.sources} >= set(fx["source_urls"])


# -- synthetic samples of formats that could not be recorded on the dev network --------------


def test_chatgpt_delta_encoding_sse():
    stream = (
        'event: delta_encoding\ndata: "v1"\n\n'
        'event: delta\ndata: {"p": "", "o": "add", "v": {"message": {"id": "m1", "author": {"role": "assistant"}, '
        '"content": {"content_type": "text", "parts": [""]}, "metadata": {"model_slug": "gpt-x"}}, '
        '"conversation_id": "c-1"}, "c": 0}\n\n'
        'event: delta\ndata: {"p": "/message/content/parts/0", "o": "append", "v": "Hel"}\n\n'
        'event: delta\ndata: {"v": "lo"}\n\n'
        'event: delta\ndata: {"p": "", "o": "patch", "v": [{"p": "/message/content/parts/0", "o": "append", "v": "!"}, '
        '{"p": "/message/status", "o": "replace", "v": "finished_successfully"}]}\n\n'
        'data: {"type": "message_stream_complete"}\n\n'
        "data: [DONE]\n\n"
    )
    p = _run(ChatGPTParser(), _resplit([stream], 5))
    assert p.snapshot()[0] == "Hello!"
    assert p.conversation_id == "c-1"
    assert p.meta["model"] == "gpt-x"
    assert p.done


def test_chatgpt_fallback_unescape():
    assert _unescape_fallback("- **Sort\\:** O(n) \\- x `a\\:b`") == "- **Sort:** O(n) - x `a\\:b`"
    assert _unescape_fallback("Done. .\nNext") == "Done.\nNext"
    assert _unescape_fallback("```\nx\\:y\n```") == "```\nx\\:y\n```"


def test_chatgpt_logged_in_sse_citations_and_cite_tags():
    msg = {
        "id": "m-cite",
        "author": {"role": "assistant"},
        "recipient": "all",
        "content": {
            "content_type": "text",
            "parts": ['Answer <Cite refs={["1"]}/> with sources'],
        },
        "metadata": {
            "model_slug": "gpt-5",
            "content_references": [{
                "title": "Primary",
                "url": "https://example.com/a?utm_source=chatgpt.com",
                "safe_urls": ["https://example.com/safe?utm_source=chatgpt.com"],
            }],
            "search_result_groups": [{
                "entries": [{"title": "Search", "url": "https://example.com/search"}],
            }],
        },
    }
    stream = "data: " + json.dumps({"message": msg, "conversation_id": "c-1"}) + "\n\n"
    p = _run(ChatGPTParser(), _resplit([stream], 7))
    text, _ = p.snapshot()
    assert "<Cite" not in text
    assert "Answer with sources" in text
    assert {s["url"] for s in p.sources} >= {
        "https://example.com/a",
        "https://example.com/safe",
        "https://example.com/search",
    }
    assert p.conversation_id == "c-1"


def test_claude_messages_sse():
    stream = (
        'event: message_start\ndata: {"type": "message_start", "message": {"uuid": "u1", "model": "claude-x"}}\n\n'
        'event: content_block_start\ndata: {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}\n\n'
        'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}\n\n'
        'event: content_block_start\ndata: {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}\n\n'
        'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hi "}}\n\n'
        'event: content_block_delta\ndata: {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "there"}}\n\n'
        'event: message_stop\ndata: {"type": "message_stop"}\n\n'
    )
    p = _run(ClaudeParser(), _resplit([stream], 9))
    assert p.snapshot() == ("Hi there", "hmm")
    assert p.done and p.meta["model"] == "claude-x"


def test_deepseek_fragments():
    stream = (
        'event: ready\ndata: {"request_message_id": 1, "response_message_id": 2}\n\n'
        'data: {"v": {"response": {"message_id": 2, "fragments": [{"type": "THINK", "content": "Let me"}], "status": "WIP"}}}\n\n'
        'data: {"p": "response/fragments/-1/content", "o": "APPEND", "v": " think"}\n\n'
        'data: {"p": "response/fragments", "o": "APPEND", "v": [{"type": "RESPONSE", "content": "Answer"}]}\n\n'
        'data: {"p": "response/fragments/-1/content", "v": ": 4"}\n\n'
        'data: {"p": "response", "o": "BATCH", "v": [{"p": "accumulated_token_usage", "v": 12}, {"p": "status", "v": "FINISHED"}]}\n\n'
    )
    p = _run(DeepSeekParser(), _resplit([stream], 11))
    assert p.snapshot() == ("Answer: 4", "Let me think")
    assert p.done


def test_qwen_phases():
    stream = (
        'data: {"response.created": {"chat_id": "q1", "response_id": "r1"}}\n\n'
        'data: {"choices": [{"delta": {"role": "assistant", "content": "plan", "phase": "think"}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "Result", "phase": "answer"}}]}\n\n'
        'data: {"choices": [{"delta": {"content": " ok", "phase": "answer", "status": "finished"}}]}\n\n'
    )
    p = _run(QwenParser(), [stream])
    assert p.snapshot() == ("Result ok", "plan")
    assert p.conversation_id == "q1"


# -- stream helpers -------------------------------------------------------------------------


def test_sse_reader_multiline_and_crlf():
    r = SSEReader()
    events = list(iter_sse_json(r, 'event: x\r\ndata: {"a":\r\ndata: 1}\r\n\r\n: comment\n\ndata: [1,'))
    events += list(iter_sse_json(r, " 2]\n\n"))
    events += list(iter_sse_json(r, None))
    assert events == [("x", {"a": 1}), (None, [1, 2])]


def test_patchdoc_ops():
    d = PatchDoc()
    d.apply_event({"v": {"a": {"list": ["x"]}, "n": 1}})
    d.apply_event({"p": "/a/list/0", "o": "append", "v": "y"})
    d.apply_event({"v": "z"})  # inherits path and op
    d.apply_event({"p": "/a/list/-", "o": "add", "v": "new"})
    d.apply_event({"p": "/n", "o": "replace", "v": 2})
    assert d.root == {"a": {"list": ["xyz", "new"]}, "n": 2}


def test_webchannel_frames():
    r = WebChannelReader()
    body = '[[0,["c","abc"]]]'
    frame = f"{len(body)}\n{body}"
    out = list(r.feed(frame[:4])) + list(r.feed(frame[4:])) + list(r.feed(None))
    assert out == [[[0, ["c", "abc"]]]]


def test_protobuf_strings():
    inner = b"\x0a\x05hello"  # field 1: "hello"
    msg = b"\x08\x96\x01" + b"\x12" + bytes([len(inner)]) + inner  # field 1 varint 150, field 2 message
    fields = pb_parse(msg)
    assert fields[0][:2] == (1, 0) and fields[0][2] == 150
    sub = pb_parse(fields[1][2])
    assert pb_str(sub[0][2]) == "hello"
    assert pb_parse(b"\xff\xff") is None


def test_chatgpt_anonymous_long_poll_timeout_is_an_error():
    parser = _run(ChatGPTParser(), ['{"status":"TIMED_OUT"}'])
    assert parser.done and parser.error and "TIMED_OUT" in parser.error
    assert parser.snapshot()[0] == ""


def test_chatgpt_implicit_patch_batch_and_entity_link_tags():
    events = [
        'event: delta\ndata: {"v":{"message":{"id":"m1","author":{"role":"assistant"},"content":{"content_type":"text","parts":["**"]},"metadata":{}},"conversation_id":"c-9"},"c":17}\n\n',
        'event: delta\ndata: {"o":"patch","v":[{"p":"/message/content/parts/0","o":"append","v":"<Entity value=\\"ChatGPT\\" category=\\"software\\"/>"}]}\n\n',
        'event: delta\ndata: {"v":[{"p":"/message/content/parts/0","o":"append","v":"** is at <Link ref=\\"r0\\" title=\\"chatgpt.com\\"/> <Cite refs=\\"[0]\\"/> (`<Entity value=\\"keep\\"/>`)."}]}\n\n',
        'data: {"type":"message_stream_complete"}\n\n',
    ]
    p = _run(ChatGPTParser(), _resplit(events, 37))
    assert p.done and p.conversation_id == "c-9"
    assert p.snapshot()[0] == '**ChatGPT** is at chatgpt.com (`<Entity value="keep"/>`).'


def test_gemini_strips_elicitations_outside_code_spans():
    from chatmux.providers.gemini import _strip_elicitations

    raw = (
        "Answer here.\n\n"
        "```xml\n<ElicitationsGroup><Elicitation/></ElicitationsGroup>\n```\n\n"
        '<ElicitationsGroup message="Next?">\n  <Elicitation label="Try" query="q"/>\n</ElicitationsGroup>'
    )
    cleaned = _strip_elicitations(raw)
    assert cleaned.endswith("```")
    assert 'message="Next?"' not in cleaned
    assert "<ElicitationsGroup><Elicitation/></ElicitationsGroup>" in cleaned
    assert _strip_elicitations("Partial answer\n<ElicitationsGroup message=\"Next") == "Partial answer"
