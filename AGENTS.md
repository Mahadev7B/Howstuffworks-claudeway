# Agent notes

## CodeGraph spike (experimental, do not merge)

`spike/codegraph-experimental` wires local CodeGraph and is meant to be deleted. The MCP entry is root `.mcp.json`: `codegraph serve --mcp --no-telemetry`. Build a gitignored index with `codegraph telemetry off` before `codegraph init --local-only`. Prefer `codegraph explore` for a multi-file flow. On this repo a ranged file read used fewer tokens than explore, and the graph misses Flask `@app.get` / `@app.post` routes (see `tools/codegraph-spike/README.md`). Delete with `git push origin --delete spike/codegraph-experimental` and `rm -rf .codegraph`.

Token-reduction estimates, with no model calls, are in `tools/codegraph-spike/TOKEN_REDUCTION.md`. Compact when retained tool results exceed 6,000 cl100k_base tokens, using `tools/codegraph-spike/compaction/HANDOFF_TEMPLATE.md`. Keep simple follow-ups off the large model per `tools/codegraph-spike/routing/ROUTING_TABLE.md`.
