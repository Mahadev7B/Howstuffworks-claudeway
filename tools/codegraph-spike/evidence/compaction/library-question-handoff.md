# Handoff

## Goal

Explain how a library question is matched to a lesson and where a duplicate lesson can be created. No app edit in this spike.

## Decisions

- The ask path does not read `published_lessons`. GET `/lesson` uses `_lookup_only`; POST uses `_track_lesson`.
- Memory key is `question.strip().lower()`. Database key is `question_hash` of the normalized question.
- `save_cached_lesson` upserts on that hash in the background. Punctuation variants can generate twice before the upsert.
- A publication is unique by slug. The same question can be staged twice under two slugs.
- `save_import` is idempotent for the same slug and bytes. A different slug still inserts.

## Files touched

- None written in the app.
- Read: `lesson_platform/db.py`, `app.py`, `lesson_platform/library.py`, `lesson_platform/library_import.py`, `tests/test_db_caches.py`.

## Open items

- CodeGraph missed `@app.get` / `@app.post` routes and attributed a test `add_url_rule` to `/explore`.
- The DDL has no UNIQUE on `source_question_hash`. The graph arm did not return that CREATE TABLE.

## Next step

If a later turn changes code, key the memory cache with `question_hash` or wait for the background save before generating. Do not deploy.
