#!/usr/bin/env python3
"""Offline token and cost estimates. No network and no model API.

Tokenizer: tiktoken cl100k_base, added per piece, the same way measure_tokens.py
produced the recorded 8,240 and 11,799 totals. Prices were copied from public
pages on 2026-12-13. Every dollar figure is an estimate, not a bill.

Workflow counted here, for each arm (ranged reads, graph):
  Turn 1, explain: recorded tool results + recorded question + recorded answer.
  Turn 2, code:    same tool results + evidence/workflow/turns.md code texts.
  Turn 3, review:  same tool results + the review texts.
Caching marks the tool results as the stable prefix. The wiring prefix also
puts a fixed system stub, AGENTS.md, and a generated repo map in front of
those excerpts. Compaction keeps turn 1 and replaces tool results on turns
2 and 3 with the filled handoff. Routing leaves turn 1 on Sonnet 5.5 and
sends turns 2 and 3 to Haiku 5.5 with the prior answer, not the tool results.
"""
from __future__ import annotations

import json
import os

import tiktoken

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, "..", ".."))
EVIDENCE = os.path.join(ROOT, "evidence")
ENC = tiktoken.get_encoding("cl100k_base")
READ_DATE = "2026-12-13"
GRAPH_FILES = [
    "ask-path.txt",
    "follow-up-track.txt",
    "library-import.txt",
    "from-calls-users.txt",
]

# Public list rates, USD per token. Read 2026-12-13.
# Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
#   and https://platform.claude.com/docs/en/build-with-claude/prompt-caching
# OpenAI:    https://developers.openai.com/api/docs/pricing
#   and https://developers.openai.com/api/docs/guides/prompt-caching
PRICES = {
    "sonnet-5.5": {"in": 2.00, "out": 10.00, "write_5m": 2.50, "write_1h": 4.00, "hit": 0.10, "min": 512},
    "haiku-5.5": {"in": 0.10, "out": 0.50, "write_5m": 0.125, "write_1h": 0.20, "hit": 0.01, "min": 512},
    "opus-5.5": {"in": 4.00, "out": 20.00, "write_5m": 5.00, "write_1h": 8.00, "hit": 0.20, "min": 512},
    "sonnet-4.6": {"in": 3.00, "out": 15.00, "write_5m": 3.75, "write_1h": 6.00, "hit": 0.30, "min": 1024},
    "gpt-6.2-sol": {"in": 2.00, "out": 10.00, "write_30m": 2.50, "write_12h": 5.00, "hit": 0.10, "min": 1024},
    "gpt-6-luna": {"in": 0.10, "out": 0.50, "write_30m": 0.125, "write_12h": 0.25, "hit": 0.01, "min": 1024},
}
SYSTEM = (
    "You are a coding agent for this Flask repository. Do not deploy, do not use "
    "DATABASE_URL, and do not call paid APIs. Read the stable prefix in this fixed "
    "order: these instructions, AGENTS.md, the repo map, then the file excerpts. "
    "The question after that prefix is the only new text.\n"
)


def tokens(text: str) -> int:
    return len(ENC.encode(text))


def read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def money(model: str, fresh: int, write: int, hit: int, output: int, ttl: str) -> float:
    price = PRICES[model]
    write_key = {"5m": "write_5m", "1h": "write_1h", "30m": "write_30m", "12h": "write_12h"}[ttl]
    usd = (fresh * price["in"] + write * price[write_key] + hit * price["hit"] + output * price["out"]) / 1_000_000
    return round(usd, 6)


def sections(path: str) -> dict[str, str]:
    text = read(path)
    found: dict[str, str] = {}
    current = None
    buf: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.startswith("## "):
            if current:
                found[current] = "".join(buf).strip() + "\n"
            current = line[3:].strip()
            buf = []
        elif current:
            buf.append(line)
    if current:
        found[current] = "".join(buf).strip() + "\n"
    return found


def repo_map() -> str:
    rows = []
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [
            name for name in dirnames
            if name not in {".git", ".codegraph", "__pycache__", ".venv", "tmp", "media_store"}
            and not name.startswith(".")
        ]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, REPO)
            with open(full, encoding="utf-8", errors="replace") as handle:
                count = sum(1 for _ in handle)
            rows.append(f"{rel} {count}")
    rows.sort()
    return "Repo map (path lines)\n" + "\n".join(rows) + "\n"


def arm_record(name: str, tool_text: str, prompt: str, answer: str) -> dict:
    tool_tokens = tokens(tool_text)
    prompt_tokens = tokens(prompt)
    answer_tokens = tokens(answer)
    total = tool_tokens + prompt_tokens + answer_tokens
    return {
        "arm": name,
        "tool_tokens": tool_tokens,
        "prompt_tokens": prompt_tokens,
        "answer_tokens": answer_tokens,
        "total_tokens": total,
    }


def workflow(record: dict, turns: dict, handoff_tokens: int, wiring_tokens: int, model: str = "sonnet-5.5") -> dict:
    """Three turns. Tool results are the recorded retrieval. Later suffixes are the workflow file."""
    excerpts = record["tool_tokens"]
    explain_in = excerpts + record["prompt_tokens"]
    explain_out = record["answer_tokens"]
    code_in_suffix = tokens(turns["code-prompt"])
    code_out = tokens(turns["code-output"])
    review_in_suffix = tokens(turns["review-prompt"])
    review_out = tokens(turns["review-output"])
    prior_answer = record["answer_tokens"]

    def uncached_turn(fresh: int, output: int) -> dict:
        return {
            "fresh_input": fresh,
            "cache_write": 0,
            "cache_read": 0,
            "output": output,
            "window_tokens": fresh + output,
            "cost_usd": money(model, fresh, 0, 0, output, "5m"),
        }

    def cached_turns(prefix: int, suffixes: list[int], outputs: list[int], ttl: str) -> dict:
        price = PRICES[model]
        applicable = prefix >= price["min"]
        turns_out = []
        if not applicable:
            for suffix, output in zip(suffixes, outputs):
                turns_out.append(uncached_turn(prefix + suffix, output))
        else:
            turns_out.append({
                "fresh_input": suffixes[0],
                "cache_write": prefix,
                "cache_read": 0,
                "output": outputs[0],
                "window_tokens": prefix + suffixes[0] + outputs[0],
                "cost_usd": money(model, suffixes[0], prefix, 0, outputs[0], ttl),
            })
            for suffix, output in zip(suffixes[1:], outputs[1:]):
                turns_out.append({
                    "fresh_input": suffix,
                    "cache_write": 0,
                    "cache_read": prefix,
                    "output": output,
                    "window_tokens": prefix + suffix + output,
                    "cost_usd": money(model, suffix, 0, prefix, output, ttl),
                })
        return {
            "cache_applies": applicable,
            "minimum_tokens": price["min"],
            "prefix_tokens": prefix,
            "window_tokens": sum(item["window_tokens"] for item in turns_out),
            "cost_usd": round(sum(item["cost_usd"] for item in turns_out), 6),
            "turns": turns_out,
        }

    plain = [
        uncached_turn(explain_in, explain_out),
        uncached_turn(excerpts + code_in_suffix, code_out),
        uncached_turn(excerpts + review_in_suffix, review_out),
    ]
    plain_cost = round(sum(item["cost_usd"] for item in plain), 6)
    plain_window = sum(item["window_tokens"] for item in plain)

    # Compaction: turn 1 unchanged. Turns 2 and 3 send the handoff, not the excerpts.
    compacted = [
        plain[0],
        uncached_turn(handoff_tokens + code_in_suffix, code_out),
        uncached_turn(handoff_tokens + review_in_suffix, review_out),
    ]

    # Routing: turn 1 stays on Sonnet with the full excerpts. Turns 2 and 3 are
    # Haiku and see only the recorded answer plus their short prompt.
    routed = [
        plain[0],
        {
            "model": "haiku-5.5",
            "fresh_input": prior_answer + code_in_suffix,
            "output": code_out,
            "window_tokens": prior_answer + code_in_suffix + code_out,
            "cost_usd": money("haiku-5.5", prior_answer + code_in_suffix, 0, 0, code_out, "5m"),
        },
        {
            "model": "haiku-5.5",
            "fresh_input": prior_answer + review_in_suffix,
            "output": review_out,
            "window_tokens": prior_answer + review_in_suffix + review_out,
            "cost_usd": money("haiku-5.5", prior_answer + review_in_suffix, 0, 0, review_out, "5m"),
        },
    ]

    # Stack: Sonnet writes the wiring prefix on turn 1. Compaction then drops the
    # excerpts. Haiku handles turns 2 and 3 from the handoff. The handoff is a new
    # prefix, so the Sonnet cache is not reused.
    stack_prefix = wiring_tokens + excerpts
    stack_turn1 = {
        "fresh_input": record["prompt_tokens"],
        "cache_write": stack_prefix,
        "output": explain_out,
        "window_tokens": stack_prefix + record["prompt_tokens"] + explain_out,
        "cost_usd": money(model, record["prompt_tokens"], stack_prefix, 0, explain_out, "5m"),
    }
    stack_later = routed[1:]  # haiku on the answer; swap input to the handoff
    stack_later = [
        {
            "model": "haiku-5.5",
            "fresh_input": handoff_tokens + code_in_suffix,
            "output": code_out,
            "window_tokens": handoff_tokens + code_in_suffix + code_out,
            "cost_usd": money("haiku-5.5", handoff_tokens + code_in_suffix, 0, 0, code_out, "5m"),
        },
        {
            "model": "haiku-5.5",
            "fresh_input": handoff_tokens + review_in_suffix,
            "output": review_out,
            "window_tokens": handoff_tokens + review_in_suffix + review_out,
            "cost_usd": money("haiku-5.5", handoff_tokens + review_in_suffix, 0, 0, review_out, "5m"),
        },
    ]

    one_turn_uncached = plain[0]["cost_usd"]
    one_turn_write = money(model, record["prompt_tokens"], excerpts, 0, explain_out, "5m")
    return {
        "recorded_total_tokens": record["total_tokens"],
        "one_turn_uncached_sonnet_5_5_usd": one_turn_uncached,
        "one_turn_cache_write_sonnet_5_5_usd": one_turn_write,
        "one_turn_cache_write_delta_usd": round(one_turn_write - one_turn_uncached, 6),
        "workflow_uncached": {"window_tokens": plain_window, "cost_usd": plain_cost},
        "workflow_cache_excerpts_5m": cached_turns(
            excerpts,
            [record["prompt_tokens"], code_in_suffix, review_in_suffix],
            [explain_out, code_out, review_out],
            "5m",
        ),
        "workflow_cache_excerpts_1h": cached_turns(
            excerpts,
            [record["prompt_tokens"], code_in_suffix, review_in_suffix],
            [explain_out, code_out, review_out],
            "1h",
        ),
        "workflow_cache_stable_prefix_5m": cached_turns(
            wiring_tokens + excerpts,
            [record["prompt_tokens"], code_in_suffix, review_in_suffix],
            [explain_out, code_out, review_out],
            "5m",
        ),
        "workflow_compaction": {
            "window_tokens": sum(item["window_tokens"] for item in compacted),
            "cost_usd": round(sum(item["cost_usd"] for item in compacted), 6),
            "turns": compacted,
        },
        "workflow_routing": {
            "window_tokens": sum(item["window_tokens"] for item in routed),
            "cost_usd": round(sum(item["cost_usd"] for item in routed), 6),
            "turns": routed,
        },
        "workflow_stacked": {
            "window_tokens": stack_turn1["window_tokens"] + sum(item["window_tokens"] for item in stack_later),
            "cost_usd": round(stack_turn1["cost_usd"] + sum(item["cost_usd"] for item in stack_later), 6),
            "note": "Turn 1 is a Sonnet 5-minute cache write of the stable prefix. Compaction then invalidates that prefix. Turns 2 and 3 are Haiku on the handoff and are below or near the 512-token cache minimum, so they are billed uncached.",
        },
    }


def main() -> None:
    prompt = read(os.path.join(EVIDENCE, "task-prompt.txt"))
    file_tools = read(os.path.join(EVIDENCE, "file-arm", "tool-results.txt"))
    file_answer = read(os.path.join(EVIDENCE, "answers", "file-arm.md"))
    graph_tools = "\n\n".join(
        read(os.path.join(EVIDENCE, "graph-arm", name)) for name in GRAPH_FILES
    )
    graph_answer = read(os.path.join(EVIDENCE, "answers", "graph-arm.md"))
    file_rec = arm_record("ranged-reads", file_tools, prompt, file_answer)
    graph_rec = arm_record("codegraph", graph_tools, prompt, graph_answer)
    if file_rec["total_tokens"] != 8240 or graph_rec["total_tokens"] != 11799:
        raise SystemExit(f"recorded totals drifted: {file_rec['total_tokens']} {graph_rec['total_tokens']}")

    turns = sections(os.path.join(EVIDENCE, "workflow", "turns.md"))
    handoff = read(os.path.join(EVIDENCE, "compaction", "library-question-handoff.md"))
    template = read(os.path.join(ROOT, "compaction", "HANDOFF_TEMPLATE.md"))
    agents = read(os.path.join(REPO, "AGENTS.md"))
    generated_map = repo_map()
    wiring = {
        "system_tokens": tokens(SYSTEM),
        "agents_tokens": tokens(agents),
        "repo_map_tokens": tokens(generated_map),
    }
    wiring_tokens = sum(wiring.values())
    handoff_tokens = tokens(handoff)
    plan_tokens = tokens(turns["plan-prompt"]) + tokens(turns["plan-output"])

    report = {
        "label": "estimate, not a bill",
        "tokenizer": "tiktoken cl100k_base",
        "price_read_date": READ_DATE,
        "sources": [
            "https://platform.claude.com/docs/en/about-claude/pricing",
            "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
            "https://developers.openai.com/api/docs/pricing",
            "https://developers.openai.com/api/docs/guides/prompt-caching",
        ],
        "recorded": {"ranged_reads": file_rec, "codegraph": graph_rec},
        "wiring_prefix_tokens": wiring,
        "wiring_prefix_total_tokens": wiring_tokens,
        "handoff_tokens": handoff_tokens,
        "empty_template_tokens": tokens(template),
        "plan_turn_tokens": plan_tokens,
        "later_turn_tokens": {
            "code_prompt": tokens(turns["code-prompt"]),
            "code_output": tokens(turns["code-output"]),
            "review_prompt": tokens(turns["review-prompt"]),
            "review_output": tokens(turns["review-output"]),
        },
        "cache_minimums": {
            "sonnet_5_5_and_haiku_5_5": 512,
            "sonnet_4_6_and_gpt_5_6_later": 1024,
            "recorded_excerpts_qualify": True,
        },
        "ranged_reads": workflow(file_rec, turns, handoff_tokens, wiring_tokens),
        "codegraph": workflow(graph_rec, turns, handoff_tokens, wiring_tokens),
        "openai_sol_cache_5m_equivalent_30m": {
            "note": "Same token split as the Anthropic excerpt cache. OpenAI 30-minute write is 1.25x and the read is $0.10 / 1M on gpt-6.2-sol. Minimum prefix 1,024.",
            "ranged_reads_cost_usd": None,
            "codegraph_cost_usd": None,
        },
    }
    for key, rec in (("ranged_reads_cost_usd", file_rec), ("codegraph_cost_usd", graph_rec)):
        excerpts = rec["tool_tokens"]
        suffixes = [rec["prompt_tokens"], tokens(turns["code-prompt"]), tokens(turns["review-prompt"])]
        outputs = [rec["answer_tokens"], tokens(turns["code-output"]), tokens(turns["review-output"])]
        cost = money("gpt-6.2-sol", suffixes[0], excerpts, 0, outputs[0], "30m")
        for suffix, output in zip(suffixes[1:], outputs[1:]):
            cost += money("gpt-6.2-sol", suffix, 0, excerpts, output, "30m")
        report["openai_sol_cache_5m_equivalent_30m"][key] = round(cost, 6)

    # Plan-only small-model turn, no excerpts. Shown so routing's planning step has a count.
    report["plan_turn_haiku_cost_usd"] = money(
        "haiku-5.5", tokens(turns["plan-prompt"]) + wiring_tokens, 0, 0, tokens(turns["plan-output"]), "5m"
    )
    report["plan_turn_sonnet_cost_usd"] = money(
        "sonnet-5.5", tokens(turns["plan-prompt"]) + wiring_tokens, 0, 0, tokens(turns["plan-output"]), "5m"
    )

    out = os.path.join(EVIDENCE, "reduction-estimates.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps({
        "recorded": report["recorded"],
        "wiring_prefix_total_tokens": wiring_tokens,
        "handoff_tokens": handoff_tokens,
        "ranged_one_turn_usd": report["ranged_reads"]["one_turn_uncached_sonnet_5_5_usd"],
        "ranged_cache_write_delta_usd": report["ranged_reads"]["one_turn_cache_write_delta_usd"],
        "ranged_workflow_uncached": report["ranged_reads"]["workflow_uncached"],
        "ranged_cache_5m": {
            "window": report["ranged_reads"]["workflow_cache_excerpts_5m"]["window_tokens"],
            "cost": report["ranged_reads"]["workflow_cache_excerpts_5m"]["cost_usd"],
        },
        "ranged_stable_5m": {
            "window": report["ranged_reads"]["workflow_cache_stable_prefix_5m"]["window_tokens"],
            "cost": report["ranged_reads"]["workflow_cache_stable_prefix_5m"]["cost_usd"],
            "prefix": report["ranged_reads"]["workflow_cache_stable_prefix_5m"]["prefix_tokens"],
        },
        "ranged_compaction": report["ranged_reads"]["workflow_compaction"]["window_tokens"],
        "ranged_compaction_usd": report["ranged_reads"]["workflow_compaction"]["cost_usd"],
        "ranged_routing_tokens": report["ranged_reads"]["workflow_routing"]["window_tokens"],
        "ranged_routing_usd": report["ranged_reads"]["workflow_routing"]["cost_usd"],
        "ranged_stacked": report["ranged_reads"]["workflow_stacked"],
        "graph_workflow_uncached": report["codegraph"]["workflow_uncached"],
        "graph_cache_5m_cost": report["codegraph"]["workflow_cache_excerpts_5m"]["cost_usd"],
        "graph_compaction_tokens": report["codegraph"]["workflow_compaction"]["window_tokens"],
        "graph_compaction_usd": report["codegraph"]["workflow_compaction"]["cost_usd"],
        "graph_routing_tokens": report["codegraph"]["workflow_routing"]["window_tokens"],
        "graph_routing_usd": report["codegraph"]["workflow_routing"]["cost_usd"],
        "graph_one_turn_usd": report["codegraph"]["one_turn_uncached_sonnet_5_5_usd"],
        "openai_cache": report["openai_sol_cache_5m_equivalent_30m"],
        "plan_haiku": report["plan_turn_haiku_cost_usd"],
        "plan_sonnet": report["plan_turn_sonnet_cost_usd"],
    }, indent=2))


if __name__ == "__main__":
    main()
