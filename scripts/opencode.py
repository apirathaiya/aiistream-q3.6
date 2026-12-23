#!/usr/bin/env python3
"""Run the OpenCode coding agent in the current directory against a running AiiStream server.

The server rejects request fields it does not support and returns tool-call parameters as strings, so OpenCode
cannot talk to it directly. This script puts a small loopback adapter between the two for as long as OpenCode runs:
  - requests: renames max_tokens and drops unsupported fields;
  - responses: moves the text before </think> to reasoning_content, converts tool-call parameters to the types
    declared in the tool schema, and adds an estimated token count so OpenCode can compact long sessions.
Generated text is never changed, and nothing is written to OpenCode's own configuration.

    scripts/serve.sh                                  # in another terminal
    python scripts/opencode.py                        # interactive
    python scripts/opencode.py run "fix the tests"    # arguments are passed to opencode
    python scripts/opencode.py --no-think ...         # no reasoning; must be the first argument
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "qwen3.6-35b-a3b-local"
REQUEST_FIELDS = {"model", "messages", "stream", "temperature", "max_completion_tokens", "seed", "tools",
                  "chat_template_kwargs"}
THINK_END = "</think>"
CHARS_PER_TOKEN = 3  # low on purpose (3.7 measured on an OpenCode prompt): compacting early beats a refused request

# The whole prompt is processed again on every step, so the agent has a short prompt and only four tools.
AGENT = {
    "mode": "primary",
    "prompt": "You are a coding assistant. Use the tools to read and change files and to run commands. "
              "Test the code you write. Be brief. Reply in the user's language.",
    "permission": {"*": "deny", "read": {"*": "allow", "*.env": "ask", "*.env.*": "ask"}, "edit": "ask", "bash": "ask"},
}


def text_of(content) -> str:
    if isinstance(content, list):
        if any(part.get("type") != "text" for part in content):
            raise ValueError("only text content is supported")
        return "\n".join(part["text"] for part in content)
    return content or ""


def to_server_request(body: dict) -> dict:
    out = {k: v for k, v in body.items() if k in REQUEST_FIELDS}
    if "max_tokens" in body:
        out["max_completion_tokens"] = body["max_tokens"]
    out["messages"] = [
        {"role": m["role"], "content": text_of(m.get("content")),
         **{k: m[k] for k in ("tool_calls", "tool_call_id") if m.get(k)}}
        for m in body["messages"]
    ]
    return out


def typed_arguments(arguments: str, schema: dict) -> str:
    """Decode the parameters the schema does not declare as strings; leave undecodable ones as generated."""
    values = json.loads(arguments)
    properties = schema.get("properties", {})
    for name, value in values.items():
        if isinstance(value, str) and properties.get(name, {}).get("type", "string") != "string":
            try:
                values[name] = json.loads(value)
            except ValueError:
                pass
    return json.dumps(values, ensure_ascii=False)


class ThinkSplitter:
    """Split streamed text at </think>, even when the marker spans several chunks."""

    def __init__(self, thinking: bool = True) -> None:
        self.pending = ""
        self.thinking = thinking

    def feed(self, text: str, last: bool = False) -> tuple[str, str]:
        if not self.thinking:
            return "", text
        self.pending += text
        before, marker, after = self.pending.partition(THINK_END)
        if marker:
            self.thinking = False
            return before, after
        keep = 0 if last else len(THINK_END) - 1
        cut = max(0, len(self.pending) - keep)
        before, self.pending = self.pending[:cut], self.pending[cut:]
        return before, ""


def adapt_stream(lines, request: dict, prompt_chars: int):
    """Yield the server's SSE chunks in the form OpenCode expects."""
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in request.get("tools") or []}
    splitter = ThinkSplitter(request.get("chat_template_kwargs", {}).get("enable_thinking", True))
    output_chars = 0
    for line in lines:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        chunk = json.loads(line[len(b"data: "):])
        if "choices" in chunk:
            choice = chunk["choices"][0]
            delta, finish = choice["delta"], choice["finish_reason"]
            calls = delta.get("tool_calls", [])
            content = delta.pop("content", None) or ""
            output_chars += len(content) + sum(len(c["function"]["arguments"]) for c in calls)
            reasoning, answer = splitter.feed(content, last=bool(calls or finish))
            if reasoning:
                delta["reasoning_content"] = reasoning
            if answer:
                delta["content"] = answer
            for call in calls:
                function = call["function"]
                function["arguments"] = typed_arguments(function["arguments"], schemas.get(function["name"], {}))
            if finish:
                prompt, completion = prompt_chars // CHARS_PER_TOKEN, output_chars // CHARS_PER_TOKEN
                chunk["usage"] = {"prompt_tokens": prompt, "completion_tokens": completion,
                                  "total_tokens": prompt + completion}
        yield chunk


class Adapter(BaseHTTPRequestHandler):
    server_url = ""

    def do_POST(self) -> None:
        try:
            request = to_server_request(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            data = json.dumps(request).encode()
            upstream = urllib.request.urlopen(urllib.request.Request(
                f"{self.server_url}/v1/chat/completions", data, {"Content-Type": "application/json"}))
        except urllib.error.HTTPError as exc:
            return self.send_body(exc.code, exc.read())
        except (urllib.error.URLError, ValueError) as exc:
            status = 400 if isinstance(exc, ValueError) else 502
            return self.send_body(status, json.dumps({"error": {"message": str(exc)}}).encode())
        with upstream:  # closing it makes the server stop generating
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in adapt_stream(upstream, request, len(data)):
                    self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # OpenCode cancelled the request

    def send_body(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        pass


def opencode_config(adapter_port: int, max_context: int, thinking: bool = True) -> dict:
    model = f"aiistream/{MODEL_ID}"
    return {
        "enabled_providers": ["aiistream"],
        "model": model,
        "small_model": model,
        "provider": {"aiistream": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "AiiStream",
            "options": {"baseURL": f"http://127.0.0.1:{adapter_port}/v1", "apiKey": "unused", "timeout": False},
            "models": {MODEL_ID: {
                "name": "Qwen3.6-35B-A3B", "reasoning": thinking, "tool_call": True,
                "options": {} if thinking else {"chat_template_kwargs": {"enable_thinking": False}},
                "limit": {"context": max_context, "output": max_context // 4},
            }},
        }},
        "default_agent": "aiistream",
        "agent": {"aiistream": AGENT, "title": {"disable": True}},
    }


def main() -> int:
    config = json.loads((ROOT / "server" / "config.json").read_text())
    Adapter.server_url = f"http://127.0.0.1:{config['port']}"
    try:
        urllib.request.urlopen(f"{Adapter.server_url}/health", timeout=5).close()
    except OSError:
        print(f"No AiiStream server at {Adapter.server_url}; start it with scripts/serve.sh", file=sys.stderr)
        return 1
    adapter = ThreadingHTTPServer(("127.0.0.1", 0), Adapter)
    threading.Thread(target=adapter.serve_forever, daemon=True).start()
    args = sys.argv[1:]
    thinking = args[:1] != ["--no-think"]
    content = json.dumps(opencode_config(adapter.server_port, config["max_context"], thinking))
    env = {**os.environ, "OPENCODE_CONFIG_CONTENT": content}
    try:
        return subprocess.run(["opencode", *(args if thinking else args[1:])], env=env).returncode
    except FileNotFoundError:
        print("opencode is not installed; see https://opencode.ai", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
