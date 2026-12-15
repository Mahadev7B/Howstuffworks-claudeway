"""Delete Owl Builders sessions that ended, or went idle, more than 30 days ago.

Homes and players are kept. This command does not read DATABASE_URL, so a
normal app shell cannot point it at the live database by accident.

Do not add a Render cron service for this. After legal review, an operator
can schedule it nightly, for example:

    0 3 * * * OWL_BUILDERS_DATABASE_URL=postgresql://... \\
        python -m lesson_platform.owl_builders_cleanup

Local checks use TEST_DATABASE_URL instead.
"""

from __future__ import annotations

import os
import sys

from lesson_platform import owl_builders_store as store


def resolve_dsn() -> str:
    dsn = os.getenv("OWL_BUILDERS_DATABASE_URL", "").strip() or os.getenv("TEST_DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit(
            "Set OWL_BUILDERS_DATABASE_URL or TEST_DATABASE_URL. "
            "This command does not read DATABASE_URL."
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
