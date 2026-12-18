-- Owl Builders Level 1.
-- PENDING LEGAL REVIEW (Lil Owl Lawyer) of new tables and 30-day retention before this migration ships.
-- Player purge (OWL_BUILDERS_RETENTION_MONTHS, default 12) is part of that review.
--
-- Idempotent. Safe on an empty database and on a database that already has
-- the app schema. No child name, age, email, IP, voice, or location.
-- No account link. The only identity is anon_token_hash, a SHA-256 of a
-- random guest token that lives in localStorage. The token is for game saves
-- only: no analytics, no A/B tests, and no join with the IP hash or the
-- question cap. It is never stored raw and never set as a cookie.
--
-- This file does not create or alter askers. A previous draft's account_id
-- column is removed if it is still present.

CREATE TABLE IF NOT EXISTS game_players (
  id              UUID PRIMARY KEY,
  anon_token_hash TEXT NOT NULL,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT game_players_anon_hash_chk CHECK (anon_token_hash ~ '^[0-9a-f]{64}$')
);

-- Upgrade a database that applied the earlier draft (account_id, nullable hash).
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_schema = 'public' AND table_name = 'game_players' AND column_name = 'account_id'
  ) THEN
    ALTER TABLE game_players DROP CONSTRAINT IF EXISTS game_players_has_identity;
    ALTER TABLE game_players DROP COLUMN account_id;
  END IF;
  IF EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conname = 'game_players_anon_hash_chk'
      AND pg_get_constraintdef(oid) LIKE '%IS NULL%'
  ) THEN
    ALTER TABLE game_players DROP CONSTRAINT game_players_anon_hash_chk;
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint WHERE conname = 'game_players_anon_hash_chk'
  ) THEN
    ALTER TABLE game_players
      ADD CONSTRAINT game_players_anon_hash_chk
      CHECK (anon_token_hash ~ '^[0-9a-f]{64}$');
  END IF;
END $$;

-- SET NOT NULL takes an exclusive lock even when the column is already required.
-- Skip it unless a previous draft left the hash nullable.
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_schema = 'public'
      AND table_name = 'game_players'
      AND column_name = 'anon_token_hash'
      AND is_nullable = 'YES'
  ) THEN
    ALTER TABLE game_players ALTER COLUMN anon_token_hash SET NOT NULL;
  END IF;
END $$;

DO $$
BEGIN
  IF EXISTS (
    SELECT 1
    FROM pg_index i
    JOIN pg_class c ON c.oid = i.indexrelid
    WHERE c.relname = 'game_players_anon_token_hash_idx'
      AND i.indpred IS NOT NULL
  ) THEN
    DROP INDEX game_players_anon_token_hash_idx;
  END IF;
END $$;

DO $$
BEGIN
  IF to_regclass('public.game_players_account_id_idx') IS NOT NULL THEN
    DROP INDEX game_players_account_id_idx;
  END IF;
  IF to_regclass('public.game_players_anon_token_hash_idx') IS NULL THEN
    CREATE UNIQUE INDEX game_players_anon_token_hash_idx
      ON game_players (anon_token_hash);
  END IF;
  IF to_regclass('public.game_players_last_seen_idx') IS NULL THEN
    CREATE INDEX game_players_last_seen_idx ON game_players (last_seen_at);
  END IF;
END $$;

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

DO $$
BEGIN
  IF to_regclass('public.game_homes_player_created_idx') IS NULL THEN
    CREATE INDEX game_homes_player_created_idx
      ON game_homes (player_id, created_at DESC);
  END IF;
END $$;

-- CHECK constraints cannot contain subqueries. This function is the shape check.
CREATE OR REPLACE FUNCTION game_homes_pieces_ok(doc jsonb)
RETURNS boolean
LANGUAGE sql
IMMUTABLE
AS $$
  SELECT doc IS NOT NULL
    AND jsonb_typeof(doc) = 'array'
    AND NOT EXISTS (
      SELECT 1
      FROM jsonb_array_elements(doc) AS piece
      WHERE jsonb_typeof(piece) <> 'object'
        OR (
          SELECT COALESCE(array_agg(key ORDER BY key), ARRAY[]::text[])
          FROM jsonb_object_keys(piece) AS key
        ) IS DISTINCT FROM ARRAY['rotation', 'size_ft', 'type', 'x', 'y']
        OR piece->>'type' NOT IN ('wall', 'floor', 'door', 'roof')
        OR jsonb_typeof(piece->'size_ft') <> 'number'
        OR jsonb_typeof(piece->'x') <> 'number'
        OR jsonb_typeof(piece->'y') <> 'number'
        OR jsonb_typeof(piece->'rotation') <> 'number'
    );
$$;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint WHERE conname = 'game_homes_piece_shape_chk'
  ) THEN
    ALTER TABLE game_homes
      ADD CONSTRAINT game_homes_piece_shape_chk
      CHECK (game_homes_pieces_ok(pieces));
  END IF;
END $$;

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
    'intro', 'wall_1', 'wall_2', 'wall_3', 'wall_4', 'floor', 'door', 'roof', 'celebrate',
    'expand', 'stair', 'upper', 'wrap', 'wings', 'garden'
  ))
);

DO $$
BEGIN
  IF to_regclass('public.game_sessions_player_updated_idx') IS NULL THEN
    CREATE INDEX game_sessions_player_updated_idx
      ON game_sessions (player_id, updated_at DESC);
  END IF;
  IF to_regclass('public.game_sessions_ended_idx') IS NULL THEN
    CREATE INDEX game_sessions_ended_idx ON game_sessions (ended_at);
  END IF;
  IF to_regclass('public.game_sessions_idle_idx') IS NULL THEN
    CREATE INDEX game_sessions_idle_idx
      ON game_sessions (updated_at) WHERE ended_at IS NULL;
  END IF;
END $$;

-- At most 20 homes per player. The app checks too; this is the backstop.
-- The trigger is created once. Later runs do not drop it.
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

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_trigger
    WHERE tgname = 'game_homes_limit_20' AND NOT tgisinternal
  ) THEN
    CREATE TRIGGER game_homes_limit_20
      BEFORE INSERT ON game_homes
      FOR EACH ROW
      EXECUTE FUNCTION game_homes_enforce_limit();
  END IF;
END $$;

-- Sessions that have ended, or gone idle, after 30 days. Homes stay until the
-- player row itself is purged.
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

-- Delete players who have not played for `months` (minimum 1). Cascades to
-- homes, level progress, and sessions.
CREATE OR REPLACE FUNCTION game_players_purge(months INTEGER)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
  removed INTEGER;
BEGIN
  IF months IS NULL OR months < 1 THEN
    RAISE EXCEPTION 'months must be at least 1';
  END IF;
  DELETE FROM game_players
  WHERE last_seen_at < NOW() - make_interval(months => months);
  GET DIAGNOSTICS removed = ROW_COUNT;
  RETURN removed;
END;
$$;

COMMENT ON TABLE game_players IS
  'Owl Builders player. anon_token_hash is SHA-256 of a random guest token used for game saves only. No child name, age, email, IP, voice, location, or account link.';

COMMENT ON TABLE game_level_progress IS
  'Per-player Owl Builders level status for levels 1 through 4. A level stays locked until the one before it is complete.';

COMMENT ON TABLE game_homes IS
  'Saved homes. Titles come from a preset list. Each piece is type, size_ft, x, y, and rotation.';

COMMENT ON TABLE game_sessions IS
  'Guided-build sessions. Cleanup deletes ended or idle rows after 30 days.';

COMMENT ON FUNCTION game_sessions_cleanup(INTEGER) IS
  'Delete Owl Builders sessions ended or idle longer than retention_days (default 30). Does not by itself delete homes or players.';

COMMENT ON FUNCTION game_players_purge(INTEGER) IS
  'Delete Owl Builders players last seen more than months ago, and their homes, progress, and sessions.';

-- Widen the step check on databases created before levels 2–4.
-- Fresh installs already include the new steps in CREATE TABLE.
DO $$
DECLARE
  def text;
BEGIN
  SELECT pg_get_constraintdef(oid) INTO def
  FROM pg_constraint
  WHERE conname = 'game_sessions_step_chk'
    AND conrelid = 'game_sessions'::regclass;
  IF def IS NULL OR position('expand' in def) = 0 THEN
    ALTER TABLE game_sessions DROP CONSTRAINT IF EXISTS game_sessions_step_chk;
    ALTER TABLE game_sessions
      ADD CONSTRAINT game_sessions_step_chk CHECK (current_step IN (
        'intro', 'wall_1', 'wall_2', 'wall_3', 'wall_4', 'floor', 'door', 'roof', 'celebrate',
        'expand', 'stair', 'upper', 'wrap', 'wings', 'garden'
      ));
  END IF;
END $$;

-- Version 2. A later boot reads this and returns before any DDL.
CREATE TABLE IF NOT EXISTS owl_builders_schema_version (
  id integer PRIMARY KEY,
  version integer NOT NULL
);

INSERT INTO owl_builders_schema_version (id, version)
VALUES (1, 2)
ON CONFLICT (id) DO UPDATE
SET version = GREATEST(owl_builders_schema_version.version, EXCLUDED.version);
