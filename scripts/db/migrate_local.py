"""Apply db/migrations/*.sql to local Docker PostgreSQL via psycopg."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from migrate_aurora import main as migrate_main


def main() -> int:
    return migrate_main(["--target", "local", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
