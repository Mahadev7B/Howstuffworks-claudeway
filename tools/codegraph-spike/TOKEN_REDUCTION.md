# Token reduction estimate

Experimental. Every token figure is a tiktoken `cl100k_base` count, added per piece the same way the recorded arms totaled **8,240** (ranged reads) and **11,799** (CodeGraph). Every dollar figure is an estimate from public list prices read on **2026-12-13**. Nothing was sent to a model. `estimate_reduction.py` recomputes this file's numbers from the recorded transcripts. Output: `evidence/reduction-estimates.json`.

The recorded one-turn totals stay the anchors. The workflow estimate is three turns that share those transcripts:

1. Explain. Recorded question, recorded tool results, recorded answer.
2. Code. Same tool results, plus the short code prompt and output in `evidence/workflow/turns.md`.
3. Review. Same tool results, plus the short review prompt and output.

Uncached, that workflow is **23,530** tokens and **$0.052596** on the ranged-read arm, and **34,233** tokens and **$0.073898** on the graph arm. Prices are Claude Sonnet 5.5 unless a row says otherwise.

## Price sheet (read 2026-12-13)

| Model | Role here | Input | Output | Cache write | Cache hit | Source |
|---|---|---:|---:|---:|---:|---|
| Claude Sonnet 5.5 | Large | $2 / 1M | $10 / 1M | $2.50 (5 min), $4 (1 hour) | $0.10 | [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing) |
| Claude Haiku 5.5 | Small, prompts under 100k | $0.10 / 1M | $0.50 / 1M | $0.125 (5 min), $0.20 (1 hour) | $0.01 | same |
| Claude Opus 5.5 | Escalation | $4 / 1M | $20 / 1M | $5 (5 min), $8 (1 hour) | $0.20 | same |
| Claude Sonnet 4.6 | Prior spike's $3 / $15 rate | $3 / 1M | $15 / 1M | $3.75 (5 min) | $0.30 | same |
| gpt-6.2-sol | OpenAI large | $2 / 1M | $10 / 1M | $2.50 (30 min), $5 (12 hour) | $0.10 | [OpenAI pricing](https://developers.openai.com/api/docs/pricing) |
| gpt-6-luna | OpenAI small | $0.10 / 1M | $0.50 / 1M | $0.125 (30 min) | $0.01 | same |

Cache rules: [Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching). Sonnet 4.6 at $3 / $15 reproduces the earlier one-turn estimates exactly: ranged **$0.032052**, graph **$0.042573**. Sonnet 5.5 reprices those same token counts to **$0.021368** and **$0.028382**.

## 1. Prompt caching

**Wiring.** Put stable text first, in a fixed order: system stub (63 tokens), `AGENTS.md` (233), generated repo map (671), then the recorded excerpts. That wiring block is **967** tokens. The recorded tool results follow it and are the stable excerpts (7,589 ranged, 11,161 graph). The new question stays after the breakpoint.

Anthropic bills `tools`, then `system`, then `messages`, up to the breakpoint. Two switches, from the caching doc: a top-level `cache_control` (automatic; the breakpoint rides the last cacheable block) or `cache_control` on a block (explicit, at most four). Use an explicit breakpoint on the last excerpt. Automatic placement on the new question writes a prefix that the next turn will not share. OpenAI, for GPT-5.6 and later, caches an identical prefix automatically. Explicit breakpoints (`prompt_cache_options.mode = explicit`) keep the changing question out of the write. Put reusable instructions in a leading developer message; top-level `instructions` are billed uncached on every request.

**Minimum, TTL, invalidation.** Anthropic minimums on the API: **512** tokens for Sonnet 5.5 and Haiku 5.5, **1,024** for Sonnet 4.6, **4,096** for Haiku 4.5. Shorter prefixes are processed uncached and no error is returned. Default TTL is **5 minutes**, measured from the start of the request, refreshed for free on a hit. A **1 hour** TTL is optional at the 2× write price. A change at or before the breakpoint misses. So does a different model, a TTL expiry, or a lookback that walks more than 20 blocks past the last write. OpenAI's minimum for GPT-5.6 and later is **1,024** tokens, not counting the hidden system message. Default lifetime is **30 minutes** at a 1.25× write; **12 hours** is a 2.5× write. The rendered prefix has to match, including model and tool definitions. Both recorded excerpt sets clear 512 and 1,024.

**Effect.** Caching does not shrink the window. The three-turn window stays **23,530** (ranged) and **34,233** (graph). It changes the bill. A 5-minute write of the excerpts, then two hits:

| Arm | Window | 5-min cache cost | 1-hour cache cost | Uncached workflow |
|---|---:|---:|---:|---:|
| Ranged reads | 23,530 | $0.027553 | $0.038936 | $0.052596 |
| CodeGraph | 34,233 | $0.037066 | $0.053808 | $0.073898 |

Against the uncached workflow that is about **48%** less on the ranged arm and **50%** less on the graph arm at the 5-minute write. The 1-hour write saves less with only two hits. The first turn alone costs **more**: the ranged write premium is **+$0.003795** ($0.025163 vs $0.021368) because nothing is read back yet. Adding the 967-token wiring block raises the ranged 5-minute workflow to **26,431** window tokens and **$0.030164**. OpenAI `gpt-6.2-sol` at the 30-minute write prices this same excerpt split at **$0.027553** (ranged) and **$0.037066** (graph), matching Sonnet 5.5 here because the posted rates match.

**Risk.** A stale cache serves the previous excerpts after a file edit until the prefix bytes change. Compaction, a TTL gap, or editing `AGENTS.md` misses. Automatic breakpoints that include the new question never hit. The 5-minute clock includes generation time.

**Stacks.** It stacks with CodeGraph by caching the graph excerpts, which are larger, so the write and the hits both cost more than caching the ranged excerpts ($0.037066 vs $0.027553) and still less than resending them. It stacks with routing when later large-model turns reuse the prefix inside the TTL. It does not stack with a compaction that deletes those excerpts before the second turn: the write is wasted. See the stacked row.

## 2. Session compaction

**Wiring.** `compaction/TRIGGER.md`: compact when retained tool-result tokens exceed **6,000**, and at the planning/coding and coding/review boundaries. Replace older tool results with `compaction/HANDOFF_TEMPLATE.md` (goal, decisions, files touched, open items, next step). Fill it by hand. Do not call a model to summarize. The empty template is 150 tokens. The filled handoff for this task is `evidence/compaction/library-question-handoff.md` at **294** tokens.

**Effect.** Turn 1 stays the full recorded turn (8,240 or 11,799). Turns 2 and 3 send the handoff instead of the excerpts.

| Arm | 3-turn window | 3-turn cost | Uncached window | Uncached cost |
|---|---:|---:|---:|---:|
| Ranged reads | 8,940 | $0.023416 | 23,530 | $0.052596 |
| CodeGraph | 12,499 | $0.030430 | 34,233 | $0.073898 |

That is **14,590** fewer window tokens than the ranged uncached workflow (62%) and **21,734** fewer than the graph workflow. The two follow-ups add **700** tokens past the recorded one-turn total, instead of **15,290** (ranged) or **22,434** (graph). Cost is about **55%** below the ranged uncached workflow and **59%** below the graph one. One turn by itself does not change: there is nothing older to replace.

**Risk.** The handoff drops line-numbered source. A later edit can miss a branch the excerpts had and the handoff did not name. 294 tokens is under Haiku's 512-token cache minimum, so the handoff itself is not cached. A wrong decision written into the handoff is what the next turn treats as fact.

**Stacks.** It stacks with routing: the small model reads the handoff. It stacks with CodeGraph the same way, and the graph arm still pays its larger first turn (12,499 vs 8,940). It fights a cache write of the excerpts if the compaction happens before the next hit.

## 3. Model routing

**Wiring.** `routing/ROUTING_TABLE.md`. Haiku 5.5 for lookups, renames, boilerplate, test scaffolds, and summaries. Sonnet 5.5 for multi-file explanation and ordinary coding. Opus 5.5 when the change touches geometry, 3D, cube animation, or video export, or when Sonnet fails a test that a reread does not explain. The recorded explain turn is architecture, so it stays on Sonnet. The plan turn, which only names files, is Haiku over the 967-token wiring prefix: **$0.000121** vs **$0.002424** on Sonnet. The code and review turns are Haiku and see the recorded answer (611 or 598 tokens), not the excerpts.

**Effect.**

| Arm | 3-turn window | 3-turn cost | Uncached window | Uncached cost |
|---|---:|---:|---:|---:|
| Ranged reads | 9,574 | $0.021534 | 23,530 | $0.052596 |
| CodeGraph | 13,107 | $0.028545 | 34,233 | $0.073898 |

The explain turn is still 8,240 or 11,799 tokens at the Sonnet price. Routing does not shrink that turn. The savings are the follow-ups: ranged workflow cost **$0.021534** is **$0.000166** above a single Sonnet turn. Against the uncached workflow that is about **59%** less money and **59%** fewer window tokens, because the follow-ups no longer carry the excerpts.

**Risk.** Haiku can miss a qualifier that was only in the excerpts. The escalation rule is the control: if the follow-up needs a line the answer did not quote, send it to Sonnet with the excerpts. A small model on the match-path, billing, or private-import edit is out of policy. Opus is the geometry and 3D tier; this transcript has no such turn, so no Opus cost is included.

**Stacks.** It stacks with compaction (Haiku reads the handoff, which is what the stacked row does on turns 2 and 3). It stacks with caching on the Sonnet turn only. It stacks with CodeGraph only as a larger Sonnet first turn; the follow-ups still use the answer text, so the graph's extra tokens do not get reread.

## What does not stack

The stacked row writes the stable prefix into a 5-minute Sonnet cache on turn 1, then compacts, which invalidates that prefix, then runs turns 2 and 3 on Haiku over the 294-token handoff. Result: ranged **9,907** tokens and **$0.027682**; graph **13,466** tokens and **$0.036482**. Both cost more than compaction alone and more than routing alone, because the cache write is never read. Cache inside a phase. Compact at the boundary. Do not pay the write and delete the prefix in the same step.

## Summary

Estimates, Sonnet 5.5 unless noted, tiktoken `cl100k_base`, prices read 2026-12-13. The 3-turn uncached workflow is the comparison inside each arm. One-turn anchors remain 8,240 and 11,799.

| Approach | Ranged 3-turn tokens | Ranged cost | vs ranged uncached | Graph 3-turn tokens | Graph cost | vs graph uncached | One recorded turn |
|---|---:|---:|---|---:|---:|---|---|
| Uncached replay | 23,530 | $0.052596 | — | 34,233 | $0.073898 | — | 8,240 / $0.021368 and 11,799 / $0.028382 |
| CodeGraph instead of ranged reads | — | — | one turn +3,559 tokens and +$0.007014 | 34,233 | $0.073898 | larger excerpts | 11,799 vs 8,240 (+43% tokens) |
| Prompt caching, 5-min write | 23,530 | $0.027553 | −48% cost, same tokens | 34,233 | $0.037066 | −50% cost, same tokens | same tokens; first turn +$0.003795 on the ranged arm |
| Compaction after turn 1 | 8,940 | $0.023416 | −14,590 tokens, −55% cost | 12,499 | $0.030430 | −21,734 tokens, −59% cost | unchanged |
| Routing, explain stays on Sonnet | 9,574 | $0.021534 | −13,956 tokens, −59% cost | 13,107 | $0.028545 | −21,126 tokens, −61% cost | explain turn unchanged |
| Stacked write-then-compact | 9,907 | $0.027682 | worse than compaction or routing alone | 13,466 | $0.036482 | worse than compaction or routing alone | pays a cache write it does not reuse |

On this transcript the cheaper follow-ups come from compaction and routing, not from CodeGraph and not from the first cached turn. Caching pays when another large-model turn reuses the same excerpts within five minutes. CodeGraph remains the approach that increased the one-turn total, from 8,240 to 11,799.
