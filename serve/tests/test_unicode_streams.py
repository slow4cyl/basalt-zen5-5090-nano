"""Preserve valid UTF-8 and escape lone surrogates even after stream headers have been sent."""
import io
import json
import threading
import unittest
from unittest.mock import patch

from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.handler import make_handler
from serve.service import Service
from serve.tests.test_responses import Server, TEMPLATE, TOOLS
from serve.util.text import ByteTokenizer


class Responses(Server):
    def test_stream_escapes_lone_surrogates_in_echoed_fields(self):
        value = "high \ud83d, low \udfff, intact café 🚀, literal \\ud83d"
        echoed = {"instructions": value, "metadata": {"label": value},
                  "tools": [{**TOOLS[0], "description": value}]}
        code, events = self.post({"model": "basalt", "input": "hi", "stream": True, **echoed})
        self.assertEqual(code, 200)
        snapshots = [e for e in events if "response" in e]
        self.assertEqual([e["type"] for e in snapshots],
                         ["response.created", "response.in_progress", "response.completed"])
        for event in snapshots:
            for key, expected in echoed.items():
                self.assertEqual(event["response"][key], expected)


class InlineStreams(unittest.TestCase):
    value = "high \ud83d, low \udfff, intact café 🚀, literal \\ud83d"

    def stream(self, anthropic, fail=None):
        def items(*args, **kwargs):
            event = {"text": "ok" if fail else self.value}
            yield ("content_block_delta", event) if anthropic else event
            if fail:
                raise fail(self.value)

        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "unused"), tok, TEMPLATE)
        handler = object.__new__(make_handler(svc))
        handler.svc = svc
        handler.wfile = io.BytesIO()
        handler.live = None
        handler._open_live = lambda *args: None
        handler._take_turn = lambda *args, **kwargs: None
        handler._sse = lambda: None
        handler._client_cancel = threading.Event
        handler._session_id = lambda req: None
        handler._pin_session = lambda: False
        handler._image_access = lambda: None
        run = handler._anthropic if anthropic else handler._openai
        generate = "anthropic_events" if anthropic else "openai_chunks"
        with patch("serve.handler_chat." + generate, items):
            run({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": True})
        raw = handler.wfile.getvalue()
        self.assertIn("intact café 🚀".encode(), raw)
        self.assertIn(b"high \\ud83d, low \\udfff", raw)
        self.assertEqual(raw.endswith(b"data: [DONE]\n\n"), not anthropic)
        self.assertEqual(b"event: error\ndata: " in raw, bool(anthropic and fail))
        return [json.loads(line[6:]) for line in raw.decode().splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"]

    def test_surrogates_in_inline_streams(self):
        for anthropic in (False, True):
            with self.subTest(anthropic=anthropic):
                self.assertEqual(self.stream(anthropic), [{"text": self.value}])

    def test_surrogates_in_inline_stream_errors(self):
        for anthropic in (False, True):
            for fail in (EngineDied, ValueError):
                with self.subTest(anthropic=anthropic, fail=fail):
                    first, err = self.stream(anthropic, fail)
                    self.assertEqual(first, {"text": "ok"})
                    self.assertEqual(err["error"]["type"], "api_error" if anthropic else "server_error")
                    self.assertTrue(err["error"]["message"].startswith(self.value))


class NanoPrompt(unittest.TestCase):
    def test_surrogates_are_repaired_only_on_the_input_side_of_nano_tool_markers(self):
        from serve.models.mistral5 import ARGS, CALL, Mistral5
        from serve.prompt import PromptText
        from serve.tests.test_mistral5_calls import Tok

        tok, dialect = Tok(), Mistral5()
        svc = Service(MockEngine(tok, "unused"), tok, dialect.template(""), model_name="m5", dialect=dialect)
        text = "🚀 \udc00x\udc01{} [TOOL_CALLS]y[ARGS]{}"
        clean = "🚀 �x�{} [TOOL_CALLS]y[ARGS]{}"
        rendered, plain, cuts = svc.render_text([{"role": "user", "content": text}], None, {})
        self.assertIn(clean, [rendered[a:b] for a, b in plain])
        prompt = PromptText(tok, rendered, plain, cuts=cuts)
        self.assertIn(clean.encode(), [rendered.encode()[a:b] for a, b in prompt.byte_spans()])
        for tag in (CALL, ARGS):
            token, = tok.encode(tag, parse_special=True)
            self.assertNotIn(token, prompt.ids())

        # The model's own decoded control IDs must still open and separate a tool call.
        parser = dialect.parser(False, [{"name": "x"}])
        events = parser.feed(dialect.control_mark(CALL) + "x" + dialect.control_mark(ARGS) + "{}") + parser.finish()
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], [("x", {})])
