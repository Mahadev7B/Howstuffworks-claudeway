# CodeGraph spike — experimental, do not merge

This branch is a deletable trial of [CodeGraph](https://github.com/colbymchenry/codegraph) (MIT, local graph, no model calls). It does not change the Flask app.

Delete it with `git push origin --delete spike/codegraph-experimental` and `rm -rf .codegraph`.

## What was installed

`@colbymchenry/codegraph@1.6.7` from npm (`npm install -g`), not the `curl | sh` installer. License MIT. The package bundles its own runtime and pulls `@colbymchenry/codegraph-linux-x64@1.6.7`. No OpenAI, Anthropic, embedding, or hosted CodeGraph API was configured or called. `codegraph serve --help` on 1.6.7 has both `--mcp` and `--no-telemetry`, so `.mcp.json` uses those flags unchanged:

```json
{
  "mcpServers": {
    "codegraph": {
      "command": "codegraph",
      "args": ["serve", "--mcp", "--no-telemetry"]
    }
  }
}
```

`.vscode/mcp.json` was not used. `.vscode/` is gitignored.

## Telemetry off, then index

`codegraph telemetry off` was run before any index. Stored config: `enabled: false`, `machine_id: null`, `consent_source: "cli"`. Effective status is disabled by `DO_NOT_TRACK` as well (`CODEGRAPH_TELEMETRY=0` and `CODEGRAPH_NO_UPDATE_CHECK=1` were also set). Transcript: `evidence/telemetry-and-flags.txt`.

Then `codegraph init --yes --local-only`. `--yes` only skipped prompts. `--local-only` wrote `.codegraph/.gitignore` containing `*`. `.codegraph/` is also in the repo `.gitignore`. First build: 78 files, 2,091 nodes, 5,149 edges, 2.3s, 26 `route` nodes. The sqlite file is about 7 MB and is not committed. A later status showed 80 files after the watcher indexed these spike scripts. Route nodes stayed at 26.

## MCP proof

`tools/codegraph-spike/mcp_probe.py` speaks newline-delimited JSON-RPC to `codegraph serve --mcp --no-telemetry`. The session log is `evidence/mcp-session.ndjson`.

- `initialize` returned server `codegraph` 1.6.7, protocol `2024-11-05`.
- `tools/list` returned one tool, `codegraph_explore` (`evidence/graph-arm/tools-list.json`). Other CodeGraph tools stay unlisted unless `CODEGRAPH_MCP_TOOLS` is set. This spike did not set it.
- Four `tools/call` invocations of `codegraph_explore` returned `isError` unset and source text. A second session (`evidence/mcp-narrow.ndjson`) called the same tool once for `question_hash`.

## Routes, callers, imports

There is no `Blueprint()` and no `register_blueprint()`. Ground truth is `app.url_map` with `DATABASE_URL` unset and `psycopg.connect` blocked (`enumerate_routes.py`, output `evidence/route-audit.txt`): 63 method+path pairs.

CodeGraph emitted 26 `route` nodes (`codegraph query route --kind route --limit 200 --json`, `evidence/routes.json`). It only kept module-level `@app.route`, and only the first method when `methods=[...]` lists more than one. The 23 nodes in `app.py` link to the right handler (`GET /login` → `site_login`, and so on).

**40 url_map entries have no application-code route node.** Full list: `evidence/route-audit.txt`. Grouped:

- Second method dropped on a captured `@app.route`: `POST /login`, `POST /logout`, `POST /lesson`, `POST /admin/login`. The GET node still points at the right function.
- Every `@app.get` and `@app.post`, including the library/explore surface and admin publication routes.
- The four private routes registered inside functions with `@app.post` / `@app.get`: `POST /api/admin/private-lessons`, `GET /api/admin/private-lessons/capabilities`, `GET /api/admin/private-lessons/<slug>`, `POST /api/admin/private-lessons/solve-a-2x2-rubiks-cube/formatting-revision`.
- Flask's default `GET /static/<path:filename>` (no decorator in the repo).

**Mis-attributed.** `tests/test_cube_lesson.py` `add_url_rule` calls became route nodes:

- `GET /` at line 57, beside the real `home` route.
- `GET /explore` at line 58. The real `explore` handler was not indexed. A route query that stops at this node attributes `/explore` to the test.
- `GET /admin/<slug>/thumbnail` at line 59. That path is not in `url_map`. The real thumbnail route is `/admin/published-lessons/<slug>/thumbnail.webp`.

Callers and callees of `get_cached_lesson` (`evidence/callers-get_cached_lesson.txt`, `evidence/callees-get_cached_lesson.txt`): callers are `_lookup_only` and `_track_lesson` in `app.py`, plus imports. Callees are `question_hash` and `_direct_connect`.

Imports of `lesson_platform/db.py` are the first 18 lines via `codegraph node --file lesson_platform/db.py --limit 18` (`evidence/imports-db.py.txt`): `hashlib`, `logging`, `os`, `re`, `time`, `ThreadPoolExecutor`, `datetime` / `timedelta`, `Any` / `Iterable` / `Mapping`, `ZoneInfo`, `psycopg`, `Jsonb`, `ConnectionPool`.

## Worked slice

The task was how a library question is matched to a lesson and where a duplicate can be created. The first `codegraph_explore` named `_track_lesson` and `_recent_key` and then trimmed their bodies. The follow-up call (`evidence/graph-arm/follow-up-track.txt`) returned those functions with line numbers, including `return question.strip().lower()` and the generate-then-`save_cached_lesson` path, without opening `app.py`. That is the slice. It is not smaller than the ranged reads below.

## Token comparison (proxy)

Same task prompt (`evidence/task-prompt.txt`). Same conclusions in `evidence/answers/file-arm.md` and `evidence/answers/graph-arm.md`. Method: `measure_tokens.py`, tiktoken `cl100k_base`. Not provider usage. No model API call.

Cost assumption, uncached, not a bill: **$3 / 1M input tokens and $15 / 1M output tokens**. Cache reads and cache writes are not modeled.

A file re-read is a later Read of a path already Read. Grep is not a read. Explore output is not a file read. Retrieval still in the window is the tool-result text (one turn, no eviction). The full window is prompt + tool results + answer.

Recorded file arm: 1 grep, then these ranges (5 of the 10 reads are re-reads of `db.py` or `app.py`): `db.py` 155–214, 468–525, 555–649, 691–737; `app.py` 540–569, 968–1071, 1396–1426; `library.py` 127–172; `library_import.py` 170–213; `tests/test_db_caches.py` 1–24.

Graph arm: 4 `codegraph_explore` calls in one MCP session (ask path, the follow-up those gaps required, staging/import, callers of `get_lesson_from_calls`). Zero file reads. `CODEGRAPH_EXPLORE_DEDUP` is off by default, so `lesson()` is served again on a later call and stays in the window twice.

| Arm | Tool calls | File re-reads | Input | Output | Total | Est. cost | Retrieval left in window | Full window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| File ranges | 11 | 5 | 7,629 | 611 | 8,240 | $0.032052 | 7,589 | 8,240 |
| CodeGraph | 4 | 0 | 11,201 | 598 | 11,799 | $0.042573 | 11,161 | 11,799 |

On this multi-file question the graph used fewer tool calls and no file re-reads, and **more** tokens: 11,799 vs 8,240 total (+43%), retrieval left behind 11,161 vs 7,589. The extra text is neighboring functions, a repeated `lesson()` handler, and blast-radius lines. Answers match on the match path, the punctuation race, the upsert, slug-only publication identity, and import idempotence.

Accuracy gaps, not different conclusions: the file arm also read the `CREATE TABLE` (no UNIQUE on `source_question_hash`) and the hash unit tests. The graph inferred the same publication rule from `_insert_publication` and did not return the DDL. The graph's `get_lesson_from_calls` result says nothing refers to it and, in the same text, that `app.py` and `__init__.py` import it. There is no caller either way.

### Narrow lookup (negative savings)

Outside notes on this tool say a single-symbol lookup often saves nothing. The same thing happened here. One Read of `lesson_platform/db.py` lines 468–477 versus one fresh `codegraph_explore` of `question_hash`:

| Arm | Tool calls | File re-reads | Input | Output | Total | Est. cost | Retrieval left | Full window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One range | 1 | 0 | 116 | 29 | 145 | $0.000783 | 110 | 145 |
| CodeGraph | 1 | 0 | 803 | 60 | 863 | $0.003309 | 797 | 863 |

The graph result lists 22 reference sites and does not include `_normalize_question`. The 10-line read includes it. About 6× the tokens, and a less complete definition.

### Whole-file counterfactual (where the graph would win)

Not the recorded before arm. If the file arm had Read all of `app.py`, `db.py`, `library.py`, `library_import.py`, and `tests/test_db_caches.py` once each, plus the same grep: 6 tool calls, 0 re-reads, input 48,628, output 611, total 49,239, retrieval 48,588, estimated cost $0.155049. Against that, the 4 explore calls are about 76% fewer tokens. The win depends on the file arm reading whole files. A ranged read of this small flow does not.

## Caching, compaction, routing

Offline estimates for those three, plus this graph arm, are in `TOKEN_REDUCTION.md`. They reuse the 8,240 and 11,799 token transcripts. No model API is called. Recompute with `estimate_reduction.py`.

## Tests

`python -m pytest -q -p no:cacheprovider --tb=line` with `DATABASE_URL` and `TEST_DATABASE_URL` unset: **10 failed, 579 passed, 16 warnings, 57 errors** in 49s. Errors and failures are missing editorial sources (`docs/editorial/first-15-lesson-script-revisions.md`) and local media packets under a sibling checkout path. This branch does not change app or test code. No database was used.

## Risks

- Supply chain: a global npm package plus a platform binary. Version pinned at 1.6.7. Telemetry is on unless disabled. This run disabled it before indexing and `machine_id` stayed null. The MCP entry also passes `--no-telemetry`. An update check to GitHub exists; `DO_NOT_TRACK` / `CODEGRAPH_NO_UPDATE_CHECK` suppress it. Do not use the curl installer if you want a pinned npm version.
- MCP permissions: `codegraph_explore` is marked read-only and not open-world, and it returns source. Anyone who can launch the server can read the indexed tree. `.gitignore` is honored, so a gitignored `.env` stays out. Do not index a tree that holds secrets you would not put in a prompt.
- Route coverage is wrong for this app's Flask style. An agent that trusts the route list will miss the library, billing, and private API, and can treat a test `add_url_rule` as `/explore`.
- Staleness: auto-sync runs only while a daemon or `serve` watcher is up. `init` started that watcher; this session's status moved from 78 to 80 files when the spike scripts appeared. Without the watcher, the index drifts until the next serve catch-up. The committed tree has no index. Each checkout must build its own, after telemetry off.
- Repo size: the database is ~7 MB and must stay untracked. `--local-only` ignores it from inside `.codegraph/`; the repo gitignore is the second latch.
- Context: default explore does not dedup across calls, and on a small repo the capped answer is larger than a careful range read. Residual context is the whole tool result, not a summary.
- No paid API, no embedding index, and no hosted CodeGraph product were used. If a future feature asks for an API key, skip it.
