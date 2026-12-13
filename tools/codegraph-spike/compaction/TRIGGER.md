# Compaction trigger

Compact the session when either condition is true:

1. Retained tool-result text exceeds **6,000** tiktoken `cl100k_base` tokens. The recorded ranged-read arm is 7,589 tool-result tokens and the graph arm is 11,161, so both cross this line before a second turn.
2. The workflow crosses a boundary: planning into coding, or coding into review.

Replacement rule: delete older tool results and earlier answers. Keep the latest user message. Insert `HANDOFF_TEMPLATE.md` filled with the goal, decisions, files touched, open items, and one next step. Do not summarize by calling a model. A cache entry whose prefix included the deleted tool results is invalid after this replacement.
