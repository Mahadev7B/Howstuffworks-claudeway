An asked question is not matched to a published library row. GET `/lesson` calls `_lookup_only`. POST `/lesson` calls `_track_lesson`. Both consult the in-memory recent cache and then `get_cached_lesson`. Neither reads `published_lessons`.

The memory key is `question.strip().lower()`, so punctuation stays. The database key is `question_hash`, the SHA-256 of `_normalize_question`: lowercase, strip, drop characters that are not word characters or whitespace, collapse whitespace. "How do rockets fly?" and "How do rockets fly!!!" share a hash and do not share a memory key. `tests/test_db_caches.py` asserts that case, punctuation, and repeated spaces collapse, and that a different question does not.

`get_cached_lesson` selects `cached_lessons` by that hash. When `ttl_days > 0` the row must be pinned or newer than the TTL. `ttl_days == 0` skips expiry. A hit increments `hit_count`.

On a miss, `_track_lesson` calls `generate_lesson`. If `meta.math_problems` is set, the lesson is returned and not saved. Otherwise `save_cached_lesson` schedules `_do_save_cached_lesson` on a background executor. The insert is `ON CONFLICT (question_hash) DO UPDATE SET lesson = EXCLUDED.lesson`. The stored question is truncated to 500 characters and is not updated on conflict. One row per hash.

Two requests that differ only by punctuation can both miss the memory cache and both miss the database before that background upsert lands, so two lessons are generated and the second overwrites the JSON. Wording that does not normalize to the same string is a different hash and becomes its own cached lesson.

`get_lesson_from_calls` matches `api_calls.question` to the raw string truncated to 500 characters, not the hash. It is imported in `app.py` and exported from `lesson_platform/__init__.py`. The grep shows no call.

`stage_cached_lesson` loads the cache row by `question_hash` and `_insert_publication` inserts `published_lessons`. The only existence check is the slug. `source_question_hash` is stored and is not a key in that function, so the same question under two slugs becomes two library rows. The DDL agrees: `slug` is the primary key and `source_question_hash` is only `NOT NULL`. `stage_editorial_lesson` inserts the same way without a cache row. `share_slug` on `cached_lessons` is unique; that does not stop a second publication.

`save_import` locks, then `_existing_matches` looks up by slug. Identical bytes return `created: False`. Different content on that slug raises `ImportConflict` and does not insert another row. A taken `sort_order` also conflicts. A new slug still inserts when the question hash already belongs to another slug. Staging does not check `sort_order`.
