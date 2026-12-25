# Handoff

Trigger: when retained tool-result tokens exceed 6,000 (tiktoken `cl100k_base`), and at each planning/coding and coding/review boundary. Replace older tool results and earlier answers with this doc. Keep the latest user request. Do not call a model to fill it.

## Goal

One sentence. What this session is trying to finish.

## Decisions

- Facts already established, each with the file that supports it.

## Files touched

- Paths written, or "none" when the session was read-only. Note paths only read.

## Open items

- Unresolved risks, missed coverage, or checks not run.

## Next step

The single next action. Stop after it.
