# Model routing

Prices below are the public list rates read on **2026-12-13**. They are not a bill. This spike did not call either API.

| Tier | Model | Task types | Input / output per 1M | Source |
|---|---|---|---|---|
| Small | Claude Haiku 5.5 | Lookups, renames, boilerplate, test scaffolding, summaries, review notes | $0.10 / $0.50 under 100k prompt tokens | https://platform.claude.com/docs/en/about-claude/pricing |
| Large | Claude Sonnet 5.5 | Multi-file explanation, ordinary coding, this library-match investigation | $2 / $10 | same page |
| Escalate | Claude Opus 5.5 | Hard geometry, 3D, cube or video rendering, architecture Sonnet got wrong | $4 / $20 | same page |

OpenAI automatic-prefix equivalents on the same date, from https://developers.openai.com/api/docs/pricing : small `gpt-6-luna` $0.10 / $0.50, large `gpt-6.2-sol` $2 / $10. Cached input is $0.01 and $0.10 per 1M.

## Escalation

Start a turn on the small tier only when every item below is true:

- The task is a lookup, rename, boilerplate edit, test scaffold, or summary.
- It does not mention geometry, 3D, the cube lesson, video export, or the lesson-match / billing / private-import path.
- The context it needs is the latest answer or the handoff, not a fresh multi-file retrieval.

Otherwise use Sonnet 5.5. Move to Opus 5.5 when the change touches rendering, 3D, or cube animation, or when a Sonnet edit fails a test that a reread of the cited lines does not explain. The recorded library-question explanation stays on Sonnet. Haiku does not take that turn.
