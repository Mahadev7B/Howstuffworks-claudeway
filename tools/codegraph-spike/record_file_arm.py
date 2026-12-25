#!/usr/bin/env python3
"""Record the plain file-reading arm: one ripgrep, then exact line ranges.

Each range is one Read. A later Read of a path already read is a file re-read.
Does not import the app and does not read the environment for DATABASE_URL.
"""
from __future__ import annotations

import json
import os
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "evidence", "file-arm")

# Ranges chosen from the grep hits: each is a complete function or the schema
# block the match pointed at. Offsets are 1-based and inclusive.
READS = [
    ("lesson_platform/db.py", 155, 214),
    ("lesson_platform/db.py", 468, 525),
    ("lesson_platform/db.py", 555, 649),
    ("lesson_platform/db.py", 691, 737),
    ("app.py", 540, 569),
    ("app.py", 968, 1071),
    ("app.py", 1396, 1426),
    ("lesson_platform/library.py", 127, 172),
    ("lesson_platform/library_import.py", 170, 213),
    ("tests/test_db_caches.py", 1, 24),
]

GREP_ARGS = [
    "rg", "-n", "--glob", "*.py",
    "-e", r"def (_normalize_question|question_hash|get_cached_lesson|save_cached_lesson|_do_save_cached_lesson|get_lesson_from_calls|cached_lesson_exists|_recent_key|_recent_get|_track_lesson|_lookup_only|_question_is_saved|stage_cached_lesson|_insert_publication|_existing_matches|save_import)\b",
    "-e", "CREATE TABLE IF NOT EXISTS (cached_lessons|published_lessons)",
    "-e", "source_question_hash",
    "-e", "get_lesson_from_calls",
]


def read_range(path: str, start: int, end: int) -> str:
    with open(os.path.join(REPO, path), encoding="utf-8") as handle:
        lines = handle.readlines()
    chunk = lines[start - 1:end]
    body = "".join(f"{start + i}|{line}" for i, line in enumerate(chunk))
    return f"Read {path} offset={start} limit={end - start + 1}\n{body}"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    grep = subprocess.run(GREP_ARGS, cwd=REPO, check=True, capture_output=True, text=True)
    tools = [{"n": 1, "tool": "grep", "text": grep.stdout}]
    seen: set[str] = set()
    rereads = []
    for index, (path, start, end) in enumerate(READS, start=2):
        if path in seen:
            rereads.append(path)
        seen.add(path)
        tools.append({
            "n": index,
            "tool": "read",
            "path": path,
            "start": start,
            "end": end,
            "reread": path in rereads or (path in seen and tools and any(
                item.get("path") == path for item in tools if item["tool"] == "read"
            )),
            "text": read_range(path, start, end),
        })
    # Fix reread flag: true only when an earlier read had the same path.
    seen = set()
    for item in tools:
        if item["tool"] != "read":
            item["reread"] = False
            continue
        item["reread"] = item["path"] in seen
        seen.add(item["path"])
    manifest = {
        "tool_calls": len(tools),
        "file_reads": sum(1 for item in tools if item["tool"] == "read"),
        "file_rereads": sum(1 for item in tools if item.get("reread")),
        "reads": [
            {"n": item["n"], "path": item.get("path"), "start": item.get("start"), "end": item.get("end"), "reread": item["reread"]}
            for item in tools
        ],
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    parts = []
    for item in tools:
        parts.append(f"\n\n===== TOOL {item['n']} {item['tool'].upper()} reread={item['reread']} =====\n")
        parts.append(item["text"])
        if not item["text"].endswith("\n"):
            parts.append("\n")
    with open(os.path.join(OUT, "tool-results.txt"), "w", encoding="utf-8") as handle:
        handle.write("".join(parts).lstrip("\n"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
