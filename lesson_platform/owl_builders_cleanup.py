"""Test-only helper for the 30-day Owl Builders session cleanup.

Production retention runs inside the app, at most once a day per process:
game_sessions_cleanup(30) and game_players_purge(OWL_BUILDERS_RETENTION_MONTHS).
Do not add a Render cron service. Do not point this command at the live
database. It reads TEST_DATABASE_URL only and does not read DATABASE_URL.

The privacy-policy section must be live before or with any flip of
OWL_BUILDERS_ENABLED.
"""

from __future__ import annotations

import os
import sys

from lesson_platform import owl_builders_store as store


def resolve_dsn() -> str:
    if os.getenv("OWL_BUILDERS_DATABASE_URL", "").strip():
        raise SystemExit(
            "This command is for the throwaway test database only. "
            "Unset OWL_BUILDERS_DATABASE_URL and set TEST_DATABASE_URL."
        )
    dsn = os.getenv("TEST_DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit(
            "Set TEST_DATABASE_URL. This command does not read DATABASE_URL."
        )
    return dsn


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    days = 30
    if args:
        if len(args) != 1 or not args[0].isdigit() or int(args[0]) < 1:
            raise SystemExit("Usage: python -m lesson_platform.owl_builders_cleanup [days]")
        days = int(args[0])
    store.use_test_database(resolve_dsn())
    removed = store.cleanup_sessions(days)
    # Count only. No ids, no tokens, no addresses.
    print(removed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
