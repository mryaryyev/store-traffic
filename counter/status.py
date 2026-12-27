"""Is a camera working right now? Decided from the times its program last reported."""

from datetime import datetime, timedelta

from counter import config

STALE = timedelta(seconds=config.STATUS_STALE_SECONDS)


def describe(running_at: datetime, picture_at: datetime | None, now: datetime):
    """Returns (state, text), state being "ok", "lost" or "stopped"."""
    if now - running_at > STALE:
        return "stopped", f"not running since {clock(running_at, now)}"
    if picture_at is None:
        return "lost", "no picture yet"
    if now - picture_at > STALE:
        return "lost", f"no picture since {clock(picture_at, now)}"
    return "ok", "connected"


def clock(moment, now):
    return f"{moment:%H:%M}" if moment.date() == now.date() else f"{moment:%d %b %H:%M}"
