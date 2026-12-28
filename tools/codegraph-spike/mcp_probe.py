#!/usr/bin/env python3
"""Speak MCP to a local `codegraph serve --mcp --no-telemetry` process.

Newline-delimited JSON-RPC, the framing this CodeGraph build uses. Records
every stdin/stdout line and each tools/call text. No API key and no model call.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--label", action="append", default=[])
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.local/bin") + os.pathsep + env.get("PATH", "")
    env["CODEGRAPH_TELEMETRY"] = "0"
    env["DO_NOT_TRACK"] = "1"
    env["CODEGRAPH_NO_UPDATE_CHECK"] = "1"
    env.pop("DATABASE_URL", None)
    env.pop("OPENAI_API_KEY", None)
    env.pop("ANTHROPIC_API_KEY", None)

    proc = subprocess.Popen(
        ["codegraph", "serve", "--mcp", "--no-telemetry"],
        cwd=REPO,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        bufsize=1,
    )
    incoming: queue.Queue = queue.Queue()
    log_lock = threading.Lock()
    log_fp = open(args.log, "w", encoding="utf-8")

    def record(direction: str, payload: str) -> None:
        with log_lock:
            log_fp.write(json.dumps({"t": time.time(), "dir": direction, "line": payload}, ensure_ascii=False) + "\n")
            log_fp.flush()

    def stdout_loop() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            record("stdout", line.rstrip("\n"))
            incoming.put(line)
        incoming.put(None)

    def stderr_loop() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            record("stderr", line.rstrip("\n"))

    threading.Thread(target=stdout_loop, daemon=True).start()
    threading.Thread(target=stderr_loop, daemon=True).start()
    next_id = 1

    def send(message: dict) -> None:
        raw = json.dumps(message, ensure_ascii=False)
        record("stdin", raw)
        assert proc.stdin is not None
        proc.stdin.write(raw + "\n")
        proc.stdin.flush()

    def reply_if_server_request(message: dict) -> bool:
        if "method" not in message or "id" not in message:
            return False
        method = message["method"]
        if method == "roots/list":
            send({
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {"roots": [{"uri": "file://" + REPO, "name": "Howstuffworks-claudeway"}]},
            })
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
        else:
            send({
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32601, "message": "spike client does not implement " + method},
            })
        return True

    def wait_id(wanted: int, timeout: float) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = incoming.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("codegraph stdout closed before a response")
            message = json.loads(line)
            if reply_if_server_request(message):
                continue
            if message.get("id") == wanted:
                return message
        raise TimeoutError(f"no response for id {wanted}")

    def request(method: str, params: dict | None, timeout: float) -> dict:
        nonlocal next_id
        message = {"jsonrpc": "2.0", "id": next_id, "method": method}
        if params is not None:
            message["params"] = params
        this_id = next_id
        next_id += 1
        send(message)
        return wait_id(this_id, timeout)

    try:
        init = request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {"roots": {"listChanged": False}},
            "clientInfo": {"name": "codegraph-spike-probe", "version": "0.1.0"},
        }, 30)
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = request("tools/list", {}, 30)
        tools = [tool.get("name") for tool in listed.get("result", {}).get("tools", [])]
        (open(os.path.join(args.out_dir, "tools-list.json"), "w", encoding="utf-8")
         .write(json.dumps(listed, indent=2, ensure_ascii=False) + "\n"))
        print("tools/list:", ", ".join(tools) or "(none)")
        if "codegraph_explore" not in tools:
            print("codegraph_explore was not listed", file=sys.stderr)
            return 2
        labels = args.label or [f"call-{i+1}" for i in range(len(args.query))]
        if len(labels) != len(args.query):
            raise SystemExit("one --label per --query")
        for label, query in zip(labels, args.query):
            result = request("tools/call", {
                "name": "codegraph_explore",
                "arguments": {"query": query, "projectPath": REPO},
            }, 120)
            path = os.path.join(args.out_dir, label + ".json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            text = ""
            content = result.get("result", {}).get("content") or []
            if content and isinstance(content, list):
                text = "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
            with open(os.path.join(args.out_dir, label + ".txt"), "w", encoding="utf-8") as handle:
                handle.write(text)
            err = result.get("error") or result.get("result", {}).get("isError")
            print(f"{label}: chars={len(text)} error={err}")
        return 0
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
        log_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())
