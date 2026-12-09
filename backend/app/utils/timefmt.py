"""Timestamps are stored in UTC. SQLite hands them back timezone-naive, so mark them UTC explicitly;
otherwise browsers parse '2026-12-06T17:37:25' as local time and show 'x hours ago'."""
from datetime import datetime, timezone


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()
