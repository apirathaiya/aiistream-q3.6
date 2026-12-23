#!/usr/bin/env python3
"""Chat with the model from the terminal.

    python scripts/chat.py                              # interactive; /clear forgets the conversation, /bye quits
    python scripts/chat.py "What is an SSD?"            # one answer, then exit
    git diff | python scripts/chat.py "Review this"     # piped text is added after the prompt

Uses the running server, or starts one and stops it on exit. The answer goes to stdout; reasoning, status and errors
go to stderr, so the output can be piped. Exit status: 0 complete answer, 1 error or incomplete answer, 2 wrong usage,
130 interrupted.
"""
from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import readline  # noqa: F401  (line editing and history in input())
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from opencode import MODEL_ID, ThinkSplitter

ROOT = Path(__file__).resolve().parents[1]
SERVER_LOG = ROOT / "server" / "logs" / "chat-server.log"
MULTILINE = '"""'


class ChatError(Exception):
    pass


def note(text: str, end: str = "\n") -> None:
    print(text, end=end, file=sys.stderr, flush=True)


def is_up(url: str) -> bool:
    try:
        urllib.request.urlopen(f"{url}/health", timeout=5).close()
        return True
    except OSError:
        return False


@contextlib.contextmanager
def server(url: str):
    """Use the running server, or run one until the block ends."""
    if is_up(url):
        yield
        return
    note("Starting the server (it checks and loads the model first)...")
    with SERVER_LOG.open("w") as log:
        # Its own session, so that Ctrl-C stops an answer and not the server.
        process = subprocess.Popen([ROOT / "scripts" / "serve.sh"], env={**os.environ, "PYTHON": sys.executable},
                                   stdout=log, stderr=log, start_new_session=True)
    try:
        while not is_up(url):
            if process.poll() is not None:
                raise ChatError(f"the server did not start; see {SERVER_LOG}")
            time.sleep(0.5)
        yield
    finally:
        process.terminate()
        process.wait()


def stream(url: str, messages: list[dict], max_tokens: int, thinking: bool):
    """Yield (reasoning, answer, finish_reason) for each chunk."""
    body = {"model": MODEL_ID, "messages": messages, "stream": True, "max_completion_tokens": max_tokens}
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    splitter = ThinkSplitter(thinking)
    try:
        with urllib.request.urlopen(request) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                chunk = json.loads(line[len(b"data: "):])
                if "error" in chunk:
                    raise ChatError(chunk["error"]["message"])
                choice = chunk["choices"][0]
                finish = choice["finish_reason"]
                yield *splitter.feed(choice["delta"].get("content") or "", last=bool(finish)), finish
    except urllib.error.HTTPError as exc:
        raise ChatError(json.load(exc)["error"]["message"]) from None
    except (OSError, http.client.HTTPException) as exc:
        raise ChatError(f"lost the server: {exc}") from None


def ask(url: str, messages: list[dict], max_tokens: int, show_thinking: bool,
        thinking: bool = True) -> tuple[str, bool]:
    """Print one answer as it arrives; return it and whether it is complete."""
    dim, reset = ("\033[2m", "\033[0m") if show_thinking and "NO_COLOR" not in os.environ else ("", "")
    answer, finish = "", None
    note(dim, end="")
    try:
        for reasoning, text, finish in stream(url, messages, max_tokens, thinking):
            if show_thinking and reasoning:
                note(reasoning, end="")
            if not answer:
                text = text.lstrip()
                if text:
                    note(reset + ("\n" if show_thinking else ""), end="")
            print(text, end="", flush=True)
            answer += text
    finally:
        note(reset, end="")
    print()
    if finish != "stop":
        reason = f": stopped at {max_tokens} tokens; see --max-tokens" if finish == "length" else ""
        note(f"[incomplete{reason}]")
    return answer, finish == "stop"


def read_message() -> str:
    text = input(">>> ")
    if text.startswith(MULTILINE):
        text = text[len(MULTILINE):]
        while not text.endswith(MULTILINE):
            text += "\n" + input("... ")
        text = text[:-len(MULTILINE)]
    return text.strip()


def interactive(url: str, system: list[dict], max_tokens: int, show_thinking: bool, thinking: bool = True) -> int:
    note(f"/clear forgets the conversation, /bye quits, Ctrl-C stops an answer, {MULTILINE} wraps several lines.")
    messages = list(system)
    while True:
        try:
            text = read_message()
        except KeyboardInterrupt:
            note("")
            continue
        except EOFError:
            note("")
            return 0
        if text == "/bye":
            return 0
        if text == "/clear":
            messages = list(system)
            continue
        if not text:
            continue
        turn = [*messages, {"role": "user", "content": text}]
        try:
            answer, _ = ask(url, turn, max_tokens, show_thinking, thinking)
            if answer:
                messages = [*turn, {"role": "assistant", "content": answer}]
        except KeyboardInterrupt:
            note("\n[stopped; this message was not kept]")
        except ChatError as exc:
            note(f"error: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="*", help="ask this and exit")
    ap.add_argument("--system", help="system prompt")
    ap.add_argument("--max-tokens", type=int, default=8192, help="limit per answer, reasoning included (default 8192)")
    ap.add_argument("--hide-thinking", action="store_true", help="do not show the model's reasoning")
    ap.add_argument("--no-think", action="store_true", help="skip the reasoning: faster, may be less accurate")
    a = ap.parse_args()
    piped = "" if sys.stdin.isatty() else sys.stdin.read()
    prompt = "\n\n".join(part for part in (" ".join(a.prompt), piped.strip()) if part)
    if not prompt and not sys.stdin.isatty():
        ap.error("empty prompt")

    system = [{"role": "system", "content": a.system}] if a.system else []
    show_thinking = sys.stderr.isatty() and not a.hide_thinking and not a.no_think
    url = f"http://127.0.0.1:{json.loads((ROOT / 'server' / 'config.json').read_text())['port']}"
    for sig in (signal.SIGTERM, signal.SIGHUP):  # closing the terminal must also stop a server started here
        signal.signal(sig, lambda *_: sys.exit(1))
    try:
        with server(url):
            if not prompt:
                return interactive(url, system, a.max_tokens, show_thinking, not a.no_think)
            messages = [*system, {"role": "user", "content": prompt}]
            _, complete = ask(url, messages, a.max_tokens, show_thinking, not a.no_think)
            return 0 if complete else 1
    except ChatError as exc:
        note(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        note("")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
