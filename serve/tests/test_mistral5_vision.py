"""Mistral 5 pictures through the server: the template's one [IMG] takes one [IMG] per row of the engine's block (its
[IMG_BREAK] and [IMG_END] rows included), through the OpenAI endpoint and over HTTP; pictures keep their order, a picture in
a later turn is read in place, and text that spells the marker stays text. The encoder is a stand-in that reports the rows
(no engine, no pack)."""
import base64
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.mistral5 import EOS, IMAGE, Mistral5
from serve.service import Service
from serve.tests.test_mistral5_calls import Tok

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()   # the stand-in encoder never decodes it
URL = "data:image/png;base64," + PNG


class Encoder:
    """The engine's encoder as the service sees it: each picture's rows, in the order it was given them."""
    in_engine = True
    mode = "dynamic"

    def __init__(self, d: Path, rows: list[int]):
        self.dir, self.rows, self.seen = d, rows, []
        self.file = d / "rows.sve"
        self.file.write_bytes(b"rows")

    def read(self, sources, allowed=None):
        return sources

    def encode(self, sources):
        self.seen.append(list(sources))
        return self.file, self.rows[:len(sources)]


class Pictures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tok = Tok()
        self.tok = tok
        self.engine = MockEngine(tok, "x", max_context=8192)
        self.engine.scripts = [tok.encode("[THINK]ok[/THINK]A red circle." + EOS, parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        self.encoder = Encoder(Path(tmp.name), [6, 9])
        dialect = Mistral5()
        self.svc = Service(self.engine, tok, dialect.template(""), model_name="m5", dialect=dialect, vision=self.encoder)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def chat(self, messages):
        req = urllib.request.Request(self.base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "m5", "max_tokens": 60, "messages": messages}).encode())
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def pads(self):
        return self.engine.last_prompt.count(self.tok.encode(IMAGE, parse_special=True)[0])

    def picture(self, *parts):
        return {"role": "user", "content": [*parts]}

    def test_area_floor_uses_cached_canvas_and_the_current_uuid_crop(self):
        from PIL import Image
        from serve.tests.test_vision_cache import dynamic
        from serve.tests.test_vision_debug import picture

        vision = self.svc.vision = dynamic()
        self.addCleanup(vision.close)
        sizes = []
        fits = {(1920, 1080): "OK 1736 0 0 5 fit=1540x868", (112, 56): "OK 10 0 0 5 fit=112x56"}

        def encode(jobs):
            replies = []
            for src, target in jobs:
                with Image.open(src) as image:
                    sizes.append(image.size)
                    replies.append(fits[image.size])
                target.write_bytes(b"rows")
            return replies

        vision.engine.encode_images = encode
        header = "X-Basalt-Image-Session"
        headers = {"Content-Type": "application/json"}

        def count(url=None, minimum=None, **options):
            part = {"type": "image_url", "uuid": "screen", "image_url": url, **options}
            body = {"model": "m5", "messages": [self.picture(part)]}
            if minimum is not None:
                body["min_image_area_percent"] = minimum
            req = urllib.request.Request(self.base + "/v1/messages/count_tokens", json.dumps(body).encode(), headers)
            with urllib.request.urlopen(req, timeout=10) as res:
                headers[header] = res.headers[header]
                return json.load(res)["input_tokens"]

        original = count("data:image/png;base64," + base64.b64encode(picture(1920, 1080)).decode())
        self.assertEqual(count(minimum=64), original)
        for _ in range(2):
            with self.assertRaises(urllib.error.HTTPError) as error:
                count(minimum=65)
            with error.exception as res:
                self.assertEqual(res.code, 400)
                self.assertIn(b"1920x1080 fits 1540x868", res.read())
            self.assertEqual(count(minimum=100, uuid_crop=[10, 20, 122, 76]), original - 1736 + 10)
        self.assertEqual(count(), original)
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            part = {"type": "image_url", "uuid": "screen", "image_url": None}
            body = {"model": "m5", "min_image_area_percent": 65, "stream": True}
            if path == "/v1/responses":
                body["input"] = [self.picture({**part, "type": "input_image"})]
            else:
                body.update(messages=[self.picture(part)], max_tokens=10)
            req = urllib.request.Request(self.base + path, json.dumps(body).encode(), headers)
            with self.subTest(path=path):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(req, timeout=10)
                with error.exception as res:
                    self.assertEqual(res.code, 400)
                    self.assertIn(b"1920x1080 fits 1540x868", res.read())
        self.assertEqual(sizes, [(1920, 1080), (112, 56)])
        self.assertEqual(self.engine.requests, [])

    def test_a_picture_takes_one_marker_per_row(self):
        r = self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "What is this?"})])
        self.assertEqual(r["choices"][0]["message"]["content"], "A red circle.")
        self.assertEqual(self.pads(), 6)
        self.assertEqual(self.encoder.seen, [[URL]])
        self.assertEqual(r["usage"]["prompt_tokens"], len(self.engine.last_prompt))

    def test_two_pictures_keep_their_order(self):
        self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "and"},
                                {"type": "image_url", "image_url": {"url": URL + "AA"}})])
        self.assertEqual(self.pads(), 15)
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])

    def test_adjacent_pictures_in_one_message_expand_contiguously(self):
        self.chat([self.picture({"type": "text", "text": "Attached:"},
                                {"type": "image_url", "image_url": {"url": URL}},
                                {"type": "image_url", "image_url": {"url": URL + "AA"}})])
        pad = self.tok.encode(IMAGE, parse_special=True)[0]
        self.assertEqual(self.pads(), 15)
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])
        first = self.engine.last_prompt.index(pad)
        self.assertEqual(self.engine.last_prompt[first:first + 15], [pad] * 15)

    def test_consecutive_image_only_user_messages(self):
        self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}),
                   self.picture({"type": "image_url", "image_url": {"url": URL + "AA"}})])
        self.assertEqual(self.pads(), 15)
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])

    def test_a_picture_in_a_later_turn(self):
        self.chat([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                   self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "this?"})])
        self.assertEqual(self.pads(), 6)
        text = self.tok.decode(self.engine.last_prompt)
        self.assertLess(text.index("hello"), text.index(IMAGE))

    def test_a_picture_in_a_tool_result(self):
        call = {"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}
        tools = [{"type": "function", "function": {"name": "shot", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
        for effort in (None, "low", "max"):
            body = {"model": "m5", "max_tokens": 60, "tools": tools, "messages": [
                {"role": "user", "content": "look"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": URL}}]}]}
            if effort:
                body["reasoning_effort"] = effort
            req = urllib.request.Request(self.base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps(body).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
            self.assertEqual(self.pads(), 6)
            self.assertLess(self.tok.decode(self.engine.last_prompt).index("[TOOL_RESULTS]"),
                            self.tok.decode(self.engine.last_prompt).index(IMAGE))

    def test_text_that_spells_the_marker_stays_text(self):
        self.chat([self.picture({"type": "text", "text": "the template writes " + IMAGE + " per picture"},
                                {"type": "image_url", "image_url": {"url": URL}})])
        self.assertEqual(self.pads(), 6)
        self.assertIn("the template writes ", self.tok.decode(self.engine.last_prompt))


if __name__ == "__main__":
    unittest.main()
