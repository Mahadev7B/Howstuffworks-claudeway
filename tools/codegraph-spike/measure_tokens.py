#!/usr/bin/env python3
"""Proxy token counts for the CodeGraph spike. No model API is called.

Tokenizer: tiktoken cl100k_base. These are not provider usage counts.
Cost assumption, uncached, not a bill: $3.00 / 1M input tokens and $15.00 / 1M
output tokens (a Sonnet-class list price). Cache creation and cache reads are
not modeled; every input token is priced as uncached input.

Input = task prompt + tool-result text.
Output = the written answer.
Total = input + output.
Retrieval still in the window = tool-result text only (single turn, no eviction).
Full window at the end = prompt + tool results + answer.
A file re-read is a Read whose path was already Read earlier. Grep is not a read.
Graph explore results are not file reads.
"""
from __future__ import annotations

import json
import os

import tiktoken

ROOT = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.join(ROOT, "evidence")
REPO = os.path.abspath(os.path.join(ROOT, "..", ".."))
ENC = tiktoken.get_encoding("cl100k_base")
IN_PRICE = 3.0 / 1_000_000
OUT_PRICE = 15.0 / 1_000_000

GRAPH_FILES = [
    "ask-path.txt",
    "follow-up-track.txt",
    "library-import.txt",
    "from-calls-users.txt",
]
WHOLE_FILES = [
    "app.py",
    "lesson_platform/db.py",
    "lesson_platform/library.py",
    "lesson_platform/library_import.py",
    "tests/test_db_caches.py",
]


def tokens(text: str) -> int:
    return len(ENC.encode(text))


def read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def money(input_tokens: int, output_tokens: int) -> float:
    return input_tokens * IN_PRICE + output_tokens * OUT_PRICE


def report(name: str, prompt: str, tool_text: str, answer: str, tool_calls: int, file_reads: int, file_rereads: int) -> dict:
    prompt_tokens = tokens(prompt)
    tool_tokens = tokens(tool_text)
    answer_tokens = tokens(answer)
    input_tokens = prompt_tokens + tool_tokens
    row = {
        "arm": name,
        "tool_calls": tool_calls,
        "file_reads": file_reads,
        "file_rereads": file_rereads,
        "prompt_tokens": prompt_tokens,
        "tool_result_tokens": tool_tokens,
        "input_tokens": input_tokens,
        "output_tokens": answer_tokens,
        "total_tokens": input_tokens + answer_tokens,
        "retrieval_still_in_window_tokens": tool_tokens,
        "full_window_tokens": input_tokens + answer_tokens,
        "estimated_cost_usd": round(money(input_tokens, answer_tokens), 6),
    }
    return row


def main() -> None:
    prompt = read(os.path.join(EVIDENCE, "task-prompt.txt"))
    file_tools = read(os.path.join(EVIDENCE, "file-arm", "tool-results.txt"))
    file_answer = read(os.path.join(EVIDENCE, "answers", "file-arm.md"))
    manifest = json.loads(read(os.path.join(EVIDENCE, "file-arm", "manifest.json")))
    graph_tools = "\n\n".join(read(os.path.join(EVIDENCE, "graph-arm", name)) for name in GRAPH_FILES)
    graph_answer = read(os.path.join(EVIDENCE, "answers", "graph-arm.md"))

    rows = [
        report("file-reading", prompt, file_tools, file_answer,
               manifest["tool_calls"], manifest["file_reads"], manifest["file_rereads"]),
        report("codegraph", prompt, graph_tools, graph_answer, 4, 0, 0),
    ]

    narrow_prompt = "What does question_hash do?\n"
    narrow_file = []
    with open(os.path.join(REPO, "lesson_platform/db.py"), encoding="utf-8") as handle:
        lines = handle.readlines()
    for number, line in enumerate(lines[467:477], start=468):
        narrow_file.append(f"{number}|{line}")
    narrow_file_text = "Read lesson_platform/db.py offset=468 limit=10\n" + "".join(narrow_file)
    narrow_graph_text = read(os.path.join(EVIDENCE, "narrow-graph", "question-hash.txt"))
    rows.append(report("narrow-file", narrow_prompt, narrow_file_text,
                       read(os.path.join(EVIDENCE, "answers", "narrow-file.md")), 1, 1, 0))
    rows.append(report("narrow-codegraph", narrow_prompt, narrow_graph_text,
                       read(os.path.join(EVIDENCE, "answers", "narrow-graph.md")), 1, 0, 0))

    # Counterfactual: one grep plus one full Read of each file the range arm opened.
    grep = file_tools.split("===== TOOL 2 ", 1)[0]
    whole = [grep]
    for path in WHOLE_FILES:
        whole.append("\n\nRead " + path + " (entire file)\n")
        whole.append(read(os.path.join(REPO, path)))
    whole_text = "".join(whole)
    rows.append(report("counterfactual-whole-files", prompt, whole_text, file_answer, 6, 5, 0))

    print("tokenizer=tiktoken cl100k_base (proxy, not a provider usage count)")
    print("price_assumption_usd_per_mtok input=3 output=15 uncached; no API call was made")
    print("graph tool calls are codegraph_explore tools/call only; initialize and tools/list are session setup")
    for row in rows:
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
