"""Unit tests for chat.py against a scripted server; its requests must pass the real server's validation."""
import contextlib, io, json, sys, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "server")]
from aiistream_server.policy import parse_chat_request  # noqa: E402
import chat  # noqa: E402


class ChatTests(unittest.TestCase):
    def setUp(self):
        test = self
        self.requests, self.status, self.script = [], 200, []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.requests.append(parse_chat_request(body, model_id=chat.MODEL_ID))
                self.send_response(test.status)
                self.end_headers()
                if test.status != 200:
                    self.wfile.write(b'{"error": {"message": "too long"}}')
                    return
                for text, finish in test.script:
                    chunk = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

            def log_message(self, *_args):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()

    def capture(self, function, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = function(*args)
        return result, out.getvalue(), err.getvalue()

    def ask(self):
        return self.capture(chat.ask, self.url, [{"role": "user", "content": "q"}], 50, True)

    def test_reasoning_stays_out_of_stdout(self):
        self.script = [("hm</th", None), ("ink>\n\nHi", None), (" you", None), ("", "stop")]
        result, out, err = self.ask()
        self.assertEqual((result, out), (("Hi you", True), "Hi you\n"))
        self.assertIn("hm", err)

    def test_cut_and_broken_answers_are_incomplete(self):
        for script in ([("hm", None), ("", "length")], [("x</think>part", None)]):
            self.script = script
            (_, complete), _, err = self.ask()
            self.assertFalse(complete)
            self.assertIn("incomplete", err)

    def test_no_think(self):
        self.script = [("Hi", None), ("", "stop")]
        result, out, _ = self.capture(chat.ask, self.url, [{"role": "user", "content": "q"}], 50, False, False)
        self.assertEqual((result, out), (("Hi", True), "Hi\n"))
        self.assertFalse(self.requests[0].enable_thinking)

    def test_server_error_is_reported(self):
        self.status = 400
        with self.assertRaisesRegex(chat.ChatError, "too long"):
            self.ask()

    def test_interactive_keeps_answers_until_clear(self):
        self.script = [("hm</think>A", None), ("", "stop")]
        with mock.patch("builtins.input", side_effect=["one", '"""two', 'lines"""', "/clear", "three", "/bye"]):
            self.capture(chat.interactive, self.url, [], 50, False)
        self.assertEqual([[m["content"] for m in r.messages] for r in self.requests],
                         [["one"], ["one", "A", "two\nlines"], ["three"]])


if __name__ == "__main__":
    unittest.main()
