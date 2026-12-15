# Internal security notes

This note describes practices that are in the code. It is for internal review. It does not say that those practices meet any regulation.

## Owl Builders

Owl Builders is off unless the environment variable `OWL_BUILDERS_ENABLED` is set. The tables below are created from `migrations/owl_builders_level1.sql` only when that flag is on. They do not store a child name, age, email, IP address, voice, or location.

`game_players` holds one row per guest save. Columns: `id` (uuid, primary key), `anon_token_hash` (text, required, SHA-256 hex), `created_at`, and `last_seen_at`. There is no account column and no link to the parent `askers` table.

`game_level_progress` holds level status for that player. Columns: `player_id` (foreign key to `game_players`, cascade delete), `game` (only `owl_builders`), `level` (1 through 4), `status` (`locked`, `in_progress`, or `complete`), `completed_at` (null until complete), and `updated_at`. The primary key is `(player_id, game, level)`.

`game_homes` holds saved homes. Columns: `id` (uuid, primary key), `player_id` (foreign key to `game_players`, cascade delete), `level` (1 through 4), `title` (one of a fixed list: Moon Nest, Star Hollow, Hoot House, Night Nook, Glow Cottage, Feather Fort, Lantern Lodge, Quiet Roost, Cloud Cabin, Pebble Place), `pieces` (json array), `exterior_style` (null in Level 1), `is_complete`, `created_at`, and `updated_at`. Each object in `pieces` has only `type` (`wall`, `floor`, `door`, or `roof`), `size_ft`, `x`, `y`, and `rotation`.

`game_sessions` holds the guided step for a build. Columns: `id` (uuid, primary key), `player_id` (foreign key to `game_players`, cascade delete), `level` (1 through 4), `current_step` (`intro`, `wall_1`, `wall_2`, `wall_3`, `wall_4`, `floor`, `door`, `roof`, or `celebrate`), `state` (json), `started_at`, `updated_at`, and `ended_at` (null until the home is complete). The app writes `state` as a CSRF token and the home id. It does not write child text there.

The only guest identifier is a random token. The browser creates it, stores it in `localStorage` under `owl-builders-player`, and sends it on requests in the `X-Owl-Player` header. The server stores only the SHA-256 hash in `anon_token_hash`. The raw token is not stored and is not written to logs. Game error logs record the exception type only. The hash is not joined with the lesson IP hash, the question cap, or analytics. The code comments on the game routes and the store say the token is for game saves only: no analytics and no A/B tests.

Ended or idle sessions are deleted after 30 days. `game_sessions_cleanup` deletes a session whose `ended_at` is older than 30 days, or whose `ended_at` is null and whose `updated_at` is older than 30 days. Homes and the player row stay. Separately, `game_players_purge` deletes a player, and through the foreign keys that player's homes, level progress, and sessions, when `last_seen_at` is older than `OWL_BUILDERS_RETENTION_MONTHS`. That value defaults to 12 and is at least 1. The number of months is to be confirmed by Mahadev. The app runs both cleanups in process, at most once a day per process, and logs only the two counts. `last_seen_at` is updated when the guest starts or resumes a session, places a piece, loads progress, or loads a home.

Delete my builds is `POST /api/owl-builders/delete`. The request must send `X-Owl-Player` and JSON `confirm: true`. The handler deletes the `game_players` row for that hash. Homes, level progress, and sessions for that player are removed by `ON DELETE CASCADE`. The response is HTTP 200 and `{"ok": true}` even when no row matched. On the page, the guest taps "Delete my builds" and then "Yes, delete them". After a successful response, the page removes the token from `localStorage` and from memory.

The app runs on Render. Production is the Render web service `howstuffworks-learning-for-kids` (`srv-d7jb0ut8nd3s73a7ic8g`) with the Render Postgres instance `Worker` (`dpg-d7jejat8nd3s73dud0e0-a`). The service reads that database through the `DATABASE_URL` environment variable. `render.yaml` still lists older names (`claudeway-db`, database name `claudeway`, database user `claudeway`, web service `howstuffworks-claudeway`). At startup, `lesson_platform/db.py` `init_db` opens one `ConnectionPool` from `DATABASE_URL` (maximum 4 connections). Owl Builders reads and writes through that same pool. A search of the application code shows no admin route and no admin page that queries `game_players`, `game_level_progress`, `game_homes`, or `game_sessions`. The only application module that queries those tables is `lesson_platform/owl_builders_store.py`, from the `/play/owl-builders` page and the `/api/owl-builders/` routes. The command `python -m lesson_platform.owl_builders_cleanup` reads `TEST_DATABASE_URL` only and does not read `DATABASE_URL`.

[TO CONFIRM: who has Render dashboard / database credential access]
