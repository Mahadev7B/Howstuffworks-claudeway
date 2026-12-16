# Internal security notes

This note describes practices that are in the code. It is for internal review. It does not say that those practices meet any regulation.

"[Mahadev] is responsible for coordinating this security program."

## Scope

"This program covers all personal information we hold about children and parents, including: ..."

What the repository actually stores:

- A one-way network code for the free-question cap. `lesson_platform/askers.py` `ip_hash` is HMAC-SHA256 of the label `free-lesson-ip|` plus the client address, keyed with `FLASK_SECRET_KEY` (or a process-only secret when that key is missing or is `dev-secret-key`). The raw address is not what is stored. The code is written on `asker_questions.ip_hash` and `api_calls.ip_hash`. `FREE_WINDOW_HOURS` defaults to 6. A value that is not a whole number, or is below 1, is treated as 6 (`lesson_platform/askers.py` `free_window_hours`). `purge_ip_hashes` sets those `ip_hash` values to NULL when `created_at` is older than that many hours. A process runs that purge at most every 15 minutes (`_PURGE_INTERVAL_S`). The `askers` table has no `ip_hash` column.
- Parent email and consent. `askers` columns include `email` (primary key), `subscription_status`, `created_at`, `last_question_at`, `consented_at`, `verified_at`, `trial_started_at`, `waitlist_choice`, `waitlist_at`, `bonus_lessons`, `more_requested_at`, `stripe_customer_id`, `stripe_subscription_id`, and `subscription_updated_at` (`lesson_platform/db.py` schema). `asker_questions` holds `email`, `question_hash`, `question`, `created_at`, `generated`, and `ip_hash`, and is deleted with the asker (`ON DELETE CASCADE`). `email_codes` holds `email`, `code_hash` (not the code), `expires_at` (15 minutes), `attempts`, `sends`, and `window_start`. Email verification runs only when SMTP settings are present and `EMAIL_VERIFICATION` is not `off` (`lesson_platform/verification.py` `required`). Kids Web Services is not yet integrated; no data sent. [TO CONFIRM: whether Kids Web Services is used outside this repository.]
- Other tables in `lesson_platform/db.py` that can hold a question, a comment, or a parent email: `feedback` (question, rating, comment, country, user agent, `client_id`; the schema still has `ip_address`, `city`, and `region` columns), `api_calls` (endpoint, question, model, token and character counts, cost, duration, success, error, `ip_hash`, country, user agent, lesson JSON; the schema still has `ip_address`, `city`, and `region`), `cached_lessons` (question text and lesson JSON), and `tts_audio` (a hash of narration text and the audio bytes, not an email). New `api_calls` and `feedback` writes pass NULL for `ip_address` (`lesson_platform/db.py` `record_api_call` and `save_feedback`). The privacy page says older feedback and activity records may still hold a city and a region (`templates/privacy.html`). `published_lessons` and `published_lesson_audio` hold curated lesson text and audio, not a per-child account.
- Owl Builders, described below. It does not store a child name, age, email, IP address, voice, or location.

The app chooses a client address from `CF-Connecting-IP` when that header is present, otherwise from `X-Forwarded-For`, otherwise from the connection address (`lesson_platform/geo.py` `_client_ip`, also called from `app.py`). The app runs on Render. That header name is what the code reads. It is not a statement that the app is hosted on Cloudflare.

## Risk assessment

"At least once a year, and before launching any feature that collects new children's data, we review internal and external risks to this information (e.g., credential theft, misconfigured access, vendor breach, excess logging) and record the result in this file."

[TO CONFIRM: date and result of the last risk review.]

## Safeguards and testing

"Safeguards include: hashing of identifiers, no access logs, error logs without identifiers, rate limiting, allowlisted inputs, scheduled deletion, and limited credential access [TO CONFIRM: who]. We test these with automated tests in the repo and review them at the annual assessment."

What the repository shows, next to that list:

- Identifiers: the free-question code is the HMAC above. The Owl Builders guest token is stored only as SHA-256 (`anon_token_hash`). Email verification stores `code_hash`, not the six-digit code.
- Access logs: the checked-in start command in `render.yaml` is `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`. The README start command is `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 180`. Neither sets `--access-logfile` or another flag that turns access logs off. There is no gunicorn config file in the repo. [TO CONFIRM: whether the running Render service disables gunicorn access logs.] Our observation of how Render behaves, not something Render documents, is that Render's request logs do not capture custom request headers such as `X-Owl-Player`.
- Error logs: Owl Builders log lines record the exception type only (`lesson_platform/owl_builders_http.py`, `lesson_platform/owl_builders_store.py`). Lesson generation does log the question text (`lesson_platform/ai_generation.py`, `logger.info("Generating lesson for question: %s", question)`).
- Rate limiting is in memory in `lesson_platform/ratelimit.py`. The address is hashed with a key that exists only in that process. The hash is not written to the database.
- Owl Builders rejects step fields outside `action`, `piece`, `session_id`, and `csrf_token`, and piece fields outside `type`, `size_ft`, `x`, `y`, and `rotation`. Home titles must be one of the ten names in the migration.
- Scheduled deletion is the IP-hash purge above and the Owl Builders purges below.
- Credential access: [TO CONFIRM: who has Render dashboard / database credential access.]

## Vendors

"We share children's or parents' data only with service providers that can keep it secure, and we get written assurances from them (e.g., hosting: Render; consent: Kids Web Services under its DPA; AI providers: [list])."

Hosting is Render, as named below. Kids Web Services is not yet integrated; no data sent. [TO CONFIRM: whether a Kids Web Services DPA applies to anything outside this repository.] [TO CONFIRM: which written assurances are on file.]

Anthropic, OpenAI, and fal.ai are processors. Question text may contain personal information kids type in.

- Anthropic, processor (`ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, and the math model setting in `lesson_platform/config.py`). `lesson_platform/ai_generation.py` sends the question text inside `A child asked: "..."`, plus the fixed system prompt, for a lesson and for a quiz. The call does not include an email address or an IP address. [TO CONFIRM: commercial API terms (no training on our data).] [TO CONFIRM: a DPA on file.] [TO CONFIRM: zero data retention if available.]
- OpenAI, processor (`OPENAI_API_KEY`, `OPENAI_TTS_MODEL`, `OPENAI_TTS_VOICE`). `lesson_platform/tts.py` and `lesson_platform/library_audio.py` send narration text to `audio.speech`. They do not send an email address or an IP address. Narration is written from the question, so it may contain personal information a child typed. [TO CONFIRM: commercial API terms (no training on our data).] [TO CONFIRM: a DPA on file.]
- fal.ai, processor (`FAL_KEY` or `FAL_API_KEY`, `FLUX_MODEL`). `lesson_platform/image_gen.py` sends an image prompt and an optional negative prompt. The prompt is taken from the lesson slide (`app.py` `_render_with_flux`), not from an email address or an IP address. The slide text can still contain personal information a child typed. [TO CONFIRM: commercial API terms (no training on our data).] [TO CONFIRM: a DPA on file.]

Calls the code makes, and what each call sends:

- ipwho.is. Closed on main. Pull request #23, "Stop third-party country lookup and self-host fonts", merged on December 15, 2026 (`8c3b676`). On that commit, `lesson_platform/geo.py` `lookup_country` returns None and makes no network call. New records show the country as unknown until an offline lookup exists. An offline lookup is not in that code. This branch still has the older `lesson_platform/geo.py`, which requests `https://ipwho.is/{ip}?fields=success,country`.
- SMTP (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, optional `MAIL_FROM`). `lesson_platform/mailer.py` sends the parent's email address and the message body. Verification messages include a six-digit code (`lesson_platform/verification.py`). The file's comment gives `smtp.gmail.com` as an example. [TO CONFIRM: the SMTP host used in production.]
- Stripe (`STRIPE_SECRET_KEY`, `STRIPE_PRICE_ID`, `STRIPE_WEBHOOK_SECRET`, optional `STRIPE_PORTAL_URL`). `lesson_platform/billing.py` `create_checkout_url` sends the parent's email as `customer_email`, `client_reference_id`, and metadata. Card numbers are not in this call. `app.py` says the Stripe webhook route stays behind the site password and that no webhook is live. [TO CONFIRM by Mahadev: Checkout route on/off in production; if off: disabled, no data sent]
- Google Fonts. Closed on main by the same pull request #23 merge on December 15, 2026. On `8c3b676`, the templates load `static/fonts/fonts.css` and do not request `fonts.googleapis.com` or `fonts.gstatic.com`. This branch still loads stylesheets from `fonts.googleapis.com` in its templates and in `static/style.css`.

## Closed gaps

ipwho.is and Google Fonts were closed on main by pull request #23, "Stop third-party country lookup and self-host fonts", merged on December 15, 2026 (`8c3b676`).

On that commit, `lookup_country` returns None and makes no network call. New records show the country as unknown until an offline lookup exists. An offline lookup is not in that code.

On that commit, the templates load `static/fonts/fonts.css`. They do not load fonts from `fonts.googleapis.com` or `fonts.gstatic.com`.

This branch does not contain those pull request #23 changes. Its `lesson_platform/geo.py` still requests ipwho.is, and its templates and `static/style.css` still load `fonts.googleapis.com`.

## Annual review

"We review and update this program at least once a year and whenever our services or risks change materially. Last reviewed: [date]."

## Retention

| Data | Why it is collected | Why it is kept | When it is deleted |
| --- | --- | --- | --- |
| Owl Builders sessions (`game_sessions`) | Remember the guided step so a build can resume | So the guest can leave and come back | 30 days after `ended_at`, or 30 days after `updated_at` when `ended_at` is null (`game_sessions_cleanup`). Also removed when that player row is deleted. |
| Owl Builders players, homes, and level progress (`game_players`, `game_homes`, `game_level_progress`) | Save the home for that guest token | So the guest can open the home again | After `OWL_BUILDERS_RETENTION_MONTHS` without a play (`last_seen_at`). Default 12, minimum 1. 2 calendar months after last play (last_seen_at). The CTO reported that Mahadev chose this at 11:59 AM ET on December 16, 2026. The code default remains 12 until OWL_BUILDERS_RETENTION_MONTHS is set to 2 in production, which needs Mahadev's OK. Also removed immediately by delete-my-builds. |
| Free-question IP hash (`asker_questions.ip_hash`, `api_calls.ip_hash`) | Count free questions for one network | So the cap can see recent questions | Set to NULL after `FREE_WINDOW_HOURS` (default 6, as above). The question row itself is not deleted by this purge. |
| Parent email and consent (`askers`, including `consented_at` and `verified_at`) | A parent agrees before a custom question, and the address receives a code when email verification is on | The asker record | No automated deletion in code. `POST /admin/askers/delete` deletes one email and, through the foreign key, its `asker_questions` (`app.py` `admin_delete_asker`). [TBD by Mahadev] |
| Questions tied to a parent email (`asker_questions.question`) | Know which questions that address already asked | The free-question cap | No automated deletion of the question text. The `ip_hash` on the row is cleared on the window above. The row is deleted when the asker is deleted. |
| Email verification codes (`email_codes`) | Check that a parent controls the address | A short check | The row is deleted when the code is accepted (`lesson_platform/verification.py` `check`). The code stops working after 15 minutes. No sweeper for an unused row was found in the code. |
| Lesson telemetry (`api_calls`) | Record cost, model, and whether a call worked | Operator review in the admin dashboard | No automated deletion of the row. `ip_hash` is cleared on the window above. New rows store `ip_address` as NULL. |
| Feedback (`feedback`) | A thumb and an optional comment on a lesson | Operator review | No automated deletion in code. New rows store `ip_address` as NULL. The route stores country and user agent (`app.py` `api_feedback`). |
| Saved generated lessons (`cached_lessons`) | Serve the same question again without calling Anthropic | Avoid a repeat paid call | No automated deletion in code. The row holds the question text. |
| Saved narration audio (`tts_audio`) | Replay narration without calling OpenAI again | Cache | No automated deletion in code. The key is a hash of the text, not an email or a token. |

## Owl Builders

Owl Builders is off unless the environment variable `OWL_BUILDERS_ENABLED` is set. The tables below are created from `migrations/owl_builders_level1.sql` only when that flag is on. They do not store a child name, age, email, IP address, voice, or location.

`game_players` holds one row per guest save. Columns: `id` (uuid, primary key), `anon_token_hash` (text, required, SHA-256 hex), `created_at`, and `last_seen_at`. There is no account column and no link to the parent `askers` table.

`game_level_progress` holds level status for that player. Columns: `player_id` (foreign key to `game_players`, cascade delete), `game` (only `owl_builders`), `level` (1 through 4), `status` (`locked`, `in_progress`, or `complete`), `completed_at` (null until complete), and `updated_at`. The primary key is `(player_id, game, level)`.

`game_homes` holds saved homes. Columns: `id` (uuid, primary key), `player_id` (foreign key to `game_players`, cascade delete), `level` (1 through 4), `title` (one of a fixed list: Moon Nest, Star Hollow, Hoot House, Night Nook, Glow Cottage, Feather Fort, Lantern Lodge, Quiet Roost, Cloud Cabin, Pebble Place), `pieces` (json array), `exterior_style` (null in Level 1), `is_complete`, `created_at`, and `updated_at`. Each object in `pieces` has only `type` (`wall`, `floor`, `door`, or `roof`), `size_ft`, `x`, `y`, and `rotation`.

`game_sessions` holds the guided step for a build. Columns: `id` (uuid, primary key), `player_id` (foreign key to `game_players`, cascade delete), `level` (1 through 4), `current_step` (`intro`, `wall_1`, `wall_2`, `wall_3`, `wall_4`, `floor`, `door`, `roof`, or `celebrate`), `state` (json), `started_at`, `updated_at`, and `ended_at` (null until the home is complete). The app writes `state` as a CSRF token and the home id. It does not write child text there.

The only guest identifier is a random token. The browser creates it, stores it in `localStorage` under `owl-builders-player`, and sends it on requests in the `X-Owl-Player` header. The server stores only the SHA-256 hash in `anon_token_hash`. The game code does not pass the raw token or the hash into its logger calls. Those calls record the exception type. The hash is not joined with the lesson IP hash, the question cap, or analytics. The code comments on the game routes and the store say the token is for game saves only: no analytics and no A/B tests. See Safeguards for what is and is not known about request logs.

Both purges run against the production database from inside the web app, and only when `OWL_BUILDERS_ENABLED` is on. `lesson_platform/owl_builders_http.py` `_install_retention_timer` starts one background thread per process. The thread calls `lesson_platform/owl_builders_store.py` `run_retention` as soon as the process starts, then wakes about every hour (`_RETENTION_TICK_S`). A successful run is not repeated until 24 hours have passed (`_RETENTION_INTERVAL_S`). A failed run does not stamp that time, so the next hourly wake tries again. `run_retention` opens a transaction on the app pool (`DATABASE_URL` on Render), takes `pg_try_advisory_xact_lock`, and calls `game_sessions_cleanup(30)` and `game_players_purge` with `OWL_BUILDERS_RETENTION_MONTHS`. If another process already holds the lock, this process does not delete. `OWL_BUILDERS_BACKGROUND=0` does not start the thread. The thread logs only the two counts, and only after the run finishes. A failed run does not set that success stamp, so the next interval tries again. [TO CONFIRM: the worker count on `howstuffworks-learning-for-kids`, which decides how many of these threads start.]

`python -m lesson_platform.owl_builders_cleanup` is a test helper only (`lesson_platform/owl_builders_cleanup.py`). It reads `TEST_DATABASE_URL`, refuses to run if `OWL_BUILDERS_DATABASE_URL` is set, does not read `DATABASE_URL`, and calls only `cleanup_sessions` (the 30-day session delete). It does not run the player purge.

Ended or idle sessions are deleted after 30 days. `game_sessions_cleanup` deletes a session whose `ended_at` is older than 30 days, or whose `ended_at` is null and whose `updated_at` is older than 30 days. Homes and the player row stay until the player purge or delete-my-builds. `game_players_purge` deletes a player, and through the foreign keys that player's homes, level progress, and sessions, when `last_seen_at` is older than `OWL_BUILDERS_RETENTION_MONTHS`. That value defaults to 12 and is at least 1. 2 calendar months after last play (last_seen_at). The CTO reported that Mahadev chose this at 11:59 AM ET on December 16, 2026. The code default remains 12 until OWL_BUILDERS_RETENTION_MONTHS is set to 2 in production, which needs Mahadev's OK. `last_seen_at` is updated when the guest starts or resumes a session, places a piece, loads progress, or loads a home. The start screen looks for a save with `GET /api/owl-builders/progress?touch=0`. That read does not create a player and does not update `last_seen_at`.

Delete my builds is `POST /api/owl-builders/delete`. The request must send `X-Owl-Player` and JSON `confirm: true`. The handler deletes the `game_players` row for that hash. Homes, level progress, and sessions for that player are removed by `ON DELETE CASCADE`. The response is HTTP 200 and `{"ok": true}` even when no row matched. On the page, the guest taps "Delete my builds" and then "Yes, delete them". After a successful response, the page removes the token from `localStorage` and from memory. The opening screen does not start a session by itself. Resume is shown only when this device already has an `owl-builders-player` token and that player has at least one home. Start fresh uses this same delete and leaves the browser token in place. The first tap only asks, and "Yes, start fresh" sends `confirm: true`. That handler does not remove `owl-builders-player` from `localStorage`. The next session then creates a new player row for that same token. "Keep my home" sends nothing. If the delete fails, the page keeps the save and says so.

The app runs on Render. Production is the Render web service `howstuffworks-learning-for-kids` (`srv-d7jb0ut8nd3s73a7ic8g`) with the Render Postgres instance `Worker` (`dpg-d7jejat8nd3s73dud0e0-a`). The service reads that database through the `DATABASE_URL` environment variable. `render.yaml` still lists older names (`claudeway-db`, database name `claudeway`, database user `claudeway`, web service `howstuffworks-claudeway`). At startup, `lesson_platform/db.py` `init_db` opens one `ConnectionPool` from `DATABASE_URL` (maximum 4 connections). Owl Builders reads and writes through that same pool. A search of the application code shows no admin route and no admin page that queries `game_players`, `game_level_progress`, `game_homes`, or `game_sessions`. The only application module that queries those tables is `lesson_platform/owl_builders_store.py`, from the `/play/owl-builders` page and the `/api/owl-builders/` routes.

[TO CONFIRM: who has Render dashboard / database credential access]
