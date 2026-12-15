-- Owl Builders Level 1.
-- PENDING LEGAL REVIEW (Lil Owl Lawyer) of new tables and 30-day retention
-- before this migration ships.
--
-- Idempotent. Safe on an empty database and on a database that already has
-- the app schema. No child name, age, email, IP, voice, or location.
--
-- account_id references askers.email because the parent account table has no
-- uuid primary key. Level 1 leaves account_id null. Guests are stored only as
-- anon_token_hash, a SHA-256 of a random token that lives in localStorage,
-- never as a cookie and never as the raw token.
--
-- The stub askers table below is created only when this file is applied to an
-- empty database, so the foreign key has a target. On a current app database
-- the real askers table already exists and CREATE TABLE IF NOT EXISTS is a
-- no-op. It does not alter columns of an existing askers table.

CREATE TABLE IF NOT EXISTS askers (
  email TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS game_players (
  id              UUID PRIMARY KEY,
  account_id      TEXT NULL REFERENCES askers(email) ON DELETE SET NULL,
  anon_token_hash TEXT NULL,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT game_players_has_identity CHECK (account_id IS NOT NULL OR anon_token_hash IS NOT NULL),
  CONSTRAINT game_players_anon_hash_chk CHECK (
    anon_token_hash IS NULL OR anon_token_hash ~ '^[0-9a-f]{64}$'
  )
);

CREATE UNIQUE INDEX IF NOT EXISTS game_players_anon_token_hash_idx
  ON game_players (anon_token_hash) WHERE anon_token_hash IS NOT NULL;

CREATE INDEX IF NOT EXISTS game_players_account_id_idx
  ON game_players (account_id) WHERE account_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS game_level_progress (
  player_id    UUID NOT NULL REFERENCES game_players(id) ON DELETE CASCADE,
  game         TEXT NOT NULL,
  level        INTEGER NOT NULL,
  status       TEXT NOT NULL,
  completed_at TIMESTAMPTZ NULL,
  updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (player_id, game, level),
  CONSTRAINT game_level_progress_game_chk CHECK (game IN ('owl_builders')),
  CONSTRAINT game_level_progress_level_chk CHECK (level BETWEEN 1 AND 4),
  CONSTRAINT game_level_progress_status_chk CHECK (status IN ('locked', 'in_progress', 'complete'))
);

CREATE TABLE IF NOT EXISTS game_homes (
  id             UUID PRIMARY KEY,
  player_id      UUID NOT NULL REFERENCES game_players(id) ON DELETE CASCADE,
  level          INTEGER NOT NULL,
  title          TEXT NOT NULL,
  pieces         JSONB NOT NULL DEFAULT '[]'::jsonb,
  exterior_style TEXT NULL,
  is_complete    BOOLEAN NOT NULL DEFAULT FALSE,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT game_homes_level_chk CHECK (level BETWEEN 1 AND 4),
  CONSTRAINT game_homes_title_chk CHECK (title IN (
    'Moon Nest', 'Star Hollow', 'Hoot House', 'Night Nook', 'Glow Cottage',
    'Feather Fort', 'Lantern Lodge', 'Quiet Roost', 'Cloud Cabin', 'Pebble Place'
  )),
  CONSTRAINT game_homes_pieces_array_chk CHECK (jsonb_typeof(pieces) = 'array')
);

CREATE INDEX IF NOT EXISTS game_homes_player_created_idx
  ON game_homes (player_id, created_at DESC);

CREATE TABLE IF NOT EXISTS game_sessions (
  id           UUID PRIMARY KEY,
  player_id    UUID NOT NULL REFERENCES game_players(id) ON DELETE CASCADE,
  level        INTEGER NOT NULL,
  current_step TEXT NOT NULL,
  state        JSONB NOT NULL DEFAULT '{}'::jsonb,
  started_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  ended_at     TIMESTAMPTZ NULL,
  CONSTRAINT game_sessions_level_chk CHECK (level BETWEEN 1 AND 4),
  CONSTRAINT game_sessions_step_chk CHECK (current_step IN (
    'intro', 'wall_1', 'wall_2', 'wall_3', 'wall_4', 'floor', 'door', 'roof', 'celebrate'
  ))
);

CREATE INDEX IF NOT EXISTS game_sessions_player_updated_idx
  ON game_sessions (player_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS game_sessions_ended_idx
  ON game_sessions (ended_at);

CREATE INDEX IF NOT EXISTS game_sessions_idle_idx
  ON game_sessions (updated_at) WHERE ended_at IS NULL;

-- At most 20 homes per player. The app checks too; this is the backstop.
CREATE OR REPLACE FUNCTION game_homes_enforce_limit()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
  homes INTEGER;
BEGIN
  SELECT COUNT(*) INTO homes FROM game_homes WHERE player_id = NEW.player_id;
  IF homes >= 20 THEN
    RAISE EXCEPTION 'owl builders home limit' USING ERRCODE = '23514';
  END IF;
  RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS game_homes_limit_20 ON game_homes;
CREATE TRIGGER game_homes_limit_20
  BEFORE INSERT ON game_homes
  FOR EACH ROW
  EXECUTE FUNCTION game_homes_enforce_limit();

-- Nightly retention for sessions only. Homes and level progress stay.
-- Deletes sessions that have ended, or that have gone idle, after 30 days.
CREATE OR REPLACE FUNCTION game_sessions_cleanup(retention_days INTEGER DEFAULT 30)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
  removed INTEGER;
BEGIN
  IF retention_days IS NULL OR retention_days < 1 THEN
    RAISE EXCEPTION 'retention_days must be at least 1';
  END IF;
  DELETE FROM game_sessions
  WHERE (ended_at IS NOT NULL AND ended_at < NOW() - make_interval(days => retention_days))
     OR (ended_at IS NULL AND updated_at < NOW() - make_interval(days => retention_days));
  GET DIAGNOSTICS removed = ROW_COUNT;
  RETURN removed;
END;
$$;

COMMENT ON TABLE game_players IS
  'Owl Builders player. No child name, age, email, IP, voice, or location. anon_token_hash is SHA-256 of a random guest token. account_id optionally references askers.email and is null in Level 1.';

COMMENT ON TABLE game_level_progress IS
  'Per-player Owl Builders level status. Level 4 stays locked until a later release.';

COMMENT ON TABLE game_homes IS
  'Saved homes. titles come from a preset list. pieces are grid placements, not free text.';

COMMENT ON TABLE game_sessions IS
  'Guided-build sessions. Cleanup deletes ended or idle rows after 30 days. Homes are kept.';

COMMENT ON FUNCTION game_sessions_cleanup(INTEGER) IS
  'Delete Owl Builders sessions ended or idle longer than retention_days (default 30). Does not delete homes or players.';
