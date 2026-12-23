#!/usr/bin/env python3
"""Run opencode.py, starting the server first if it is not running and stopping it on exit."""
import json
import signal
import sys

import chat
import opencode


def main() -> int:
    port = json.loads((chat.ROOT / "server" / "config.json").read_text())["port"]
    for sig in (signal.SIGTERM, signal.SIGHUP):  # closing the terminal must also stop a server started here
        signal.signal(sig, lambda *_: sys.exit(1))
    try:
        with chat.server(f"http://127.0.0.1:{port}"):
            return opencode.main()
    except chat.ChatError as exc:
        chat.note(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
