# Later-turn text

Counted by `estimate_reduction.py`. These are the planning, coding, and review lines used for the offline estimate. They are not model output.

## plan-prompt

List which files hold the lesson-match path. Do not open them again.

## plan-output

Read `lesson_platform/db.py`, `app.py`, `lesson_platform/library.py`, and `lesson_platform/library_import.py`. Matching is `question_hash`. Duplicates are a background upsert race and a slug-only publication insert.

## code-prompt

Name the function a patch would change so punctuation variants cannot generate twice. Do not edit files.

## code-output

`save_cached_lesson` schedules `_do_save_cached_lesson` on a background executor. Key `_recent_key` with `question_hash`, or wait for that write, before `generate_lesson`. No file was edited.

## review-prompt

Check the explanation for a claim the reads do not support.

## review-output

The explanation matches the reads: hash normalization, slug identity, and import idempotence. It does not invent a unique index on `source_question_hash`. No app change.
