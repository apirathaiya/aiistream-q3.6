"""Unit tests for the OpenCode adapter: every adapted request must pass the server's own validation."""
import json, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "server")]
from aiistream_server.policy import RequestError, parse_chat_request  # noqa: E402
from opencode import AGENT, MODEL_ID, ThinkSplitter, adapt_stream, to_server_request, typed_arguments  # noqa: E402

READ = {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}
CALL = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "1", "limit": "20"}'}}
REQUEST = {
    "model": MODEL_ID, "max_tokens": 100, "stream": True, "stream_options": {"include_usage": True},
    "tool_choice": "auto",
    "tools": [{"type": "function", "function": {"name": "read", "description": "read a file", "parameters": READ}}],
    "messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "assistant", "content": None, "reasoning_content": "r", "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "c1", "content": ""},
    ],
}


def sse(delta, finish=None):
    return b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}).encode() + b"\n"


class RequestTests(unittest.TestCase):
    def test_server_rejects_original_and_accepts_adapted(self):
        with self.assertRaises(RequestError):
            parse_chat_request(REQUEST, model_id=MODEL_ID)
        parsed = parse_chat_request(to_server_request(REQUEST), model_id=MODEL_ID)
        self.assertEqual(parsed.max_completion_tokens, 100)
        self.assertEqual(parsed.messages[1]["content"], "a\nb")
        self.assertEqual(parsed.messages[2]["tool_calls"], [CALL])

    def test_images_are_refused(self):
        with self.assertRaises(ValueError):
            to_server_request({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})


class ResponseTests(unittest.TestCase):
    def test_marker_split_across_chunks(self):
        splitter = ThinkSplitter()
        parts = [splitter.feed(t) for t in ("a <b> ", "</th", "ink>\n\nc", "d")]
        self.assertEqual("".join(r for r, _ in parts), "a <b> ")
        self.assertEqual("".join(a for _, a in parts), "\n\ncd")

    def test_arguments_follow_the_schema(self):
        self.assertEqual(json.loads(typed_arguments('{"path": "1", "limit": "20"}', READ)), {"path": "1", "limit": 20})
        self.assertEqual(json.loads(typed_arguments('{"limit": "many"}', READ)), {"limit": "many"})

    def test_no_think_stream_is_all_answer(self):
        request = {"chat_template_kwargs": {"enable_thinking": False}}
        chunks = list(adapt_stream([sse({"content": "Hi"}), sse({}, "stop")], request, 0))
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"content": "Hi"})

    def test_stream(self):
        lines = [sse({"role": "assistant"}), sse({"content": "hm"}), sse({"tool_calls": [{"index": 0, **CALL}]}),
                 sse({}, "tool_calls"), b"data: [DONE]\n"]
        chunks = list(adapt_stream(lines, REQUEST, 300))
        deltas = [c["choices"][0]["delta"] for c in chunks]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "hm")
        self.assertEqual(json.loads(deltas[2]["tool_calls"][0]["function"]["arguments"])["limit"], 20)
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens"], 100)


class AgentTests(unittest.TestCase):
    def test_edits_and_commands_need_approval(self):
        self.assertEqual((AGENT["permission"]["edit"], AGENT["permission"]["bash"]), ("ask", "ask"))
        self.assertNotIn("tools", AGENT)  # OpenCode turns enabled "tools" into "allow", overriding "ask"


if __name__ == "__main__":
    unittest.main()
