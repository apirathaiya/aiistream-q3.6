"""Unit tests for the OpenCode adapter: every adapted request must pass the server's own validation."""
import json, sys, tempfile, unittest
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "server")]
from aiistream_server.policy import RequestError, parse_chat_request  # noqa: E402
from opencode import (AGENT, MODEL_ID, ThinkSplitter, adapt_stream, opencode_config, project_instructions,  # noqa: E402
                      to_server_request, typed_arguments)

READ = {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}
CALL = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "1", "limit": "20"}'}}
REQUEST = {
    "model": MODEL_ID, "max_tokens": 100, "stream": True, "stream_options": {"include_usage": True},
    "tool_choice": "auto",
    "tools": [{"type": "function", "function": {"name": "read", "description": "read a file", "parameters": READ,
                                            "strict": False}}],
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
    def effect(self, config, action):
        return [r["effect"] for r in config["agents"]["aiistream"]["permissions"] if fnmatch(action, r["action"])][-1]

    def test_edits_and_commands_need_approval(self):
        config = opencode_config(1, 100)
        self.assertEqual([self.effect(config, a) for a in ("edit", "shell", "webfetch")], ["ask", "ask", "deny"])

    def test_only_the_local_provider_is_allowed(self):
        self.assertEqual([(p["resource"], p["effect"]) for p in opencode_config(1, 100)["policies"]],
                         [("*", "deny"), ("aiistream", "allow")])

    def test_browser_is_added_only_when_installed(self):
        without, config = opencode_config(1, 100), opencode_config(1, 100, obscura="/bin/obscura")
        self.assertEqual((without["mcp"]["servers"], without["agents"]["aiistream"]), ({}, AGENT))
        self.assertEqual(config["mcp"]["servers"]["obscura"]["command"][:2], ["/bin/obscura", "mcp"])
        actions = ("navigate", "evaluate", "markdown", "screenshot")
        self.assertEqual([self.effect(config, f"obscura_browser_{a}") for a in actions], ["ask", "ask", "allow", "deny"])

    def test_project_instructions_stop_at_the_repository_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, sub = Path(tmp, "repo"), Path(tmp, "repo", "a", "b")
            sub.mkdir(parents=True)
            for folder in (Path(tmp), repo, sub):
                (folder / "AGENTS.md").touch()
            self.assertEqual(project_instructions(sub), [str(sub / "AGENTS.md")])  # no repository: only this directory
            (repo / ".git").mkdir()
            self.assertEqual(project_instructions(sub), [str(repo / "AGENTS.md"), str(sub / "AGENTS.md")])


if __name__ == "__main__":
    unittest.main()
