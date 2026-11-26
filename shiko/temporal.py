"""Absolute-time grounding for extracted claims.

The source event's ``observed_at`` is the anchor. A claim may contain a
relative expression ("tomorrow at 2pm", "3 days ago") that would otherwise be
unusable for temporal recall. This module resolves only clear, bounded
expressions; ambiguous or unrecognised text returns ``None`` so the caller can
fall back to the source-event timestamp without inventing a date.

It is deliberately deterministic: no model call, no wall clock, no locale
guessing beyond English month/weekday names.
"""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone, tzinfo

__all__ = ["parse_datetime", "resolve_relative_time"]

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}
_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

_ISO_RE = re.compile(
    r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"(?:[T ](?P<hour>\d{2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?)?"
    r"(?P<tz>Z|[+-]\d{2}:\d{2})?\b"
)
_MONTH_RE = re.compile(
    r"\b(?P<month>" + "|".join(_MONTHS) + r")\s+"
    r"(?P<day>\d{1,2}),?\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)
_DAY_WORD_RE = re.compile(r"\b(?P<word>today|yesterday|tomorrow)\b", re.IGNORECASE)
_PERIOD_RE = re.compile(r"\b(?P<direction>next|last)\s+(?P<period>week|month|year)\b", re.IGNORECASE)
_OFFSET_RE = re.compile(
    r"\b(?:(?P<in>in|after)\s+(?P<n1>\d{1,3})\s+(?P<unit1>day|week|month|year)s?"
    r"|(?P<n2>\d{1,3})\s+(?P<unit2>day|week|month|year)s?\s+(?P<ago>ago))\b",
    re.IGNORECASE,
)
_WEEKDAY_RE = re.compile(
    r"\b(?P<direction>next|last)\s+(?P<weekday>" + "|".join(_WEEKDAYS) + r")\b",
    re.IGNORECASE,
)
_NOW_RE = re.compile(r"\b(?:right\s+now|currently|now)\b", re.IGNORECASE)
_TIME_RE = re.compile(r"\b(?:at\s+)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)\b", re.IGNORECASE)
_TIME24_RE = re.compile(r"\b(?P<hour>[01]?\d|2[0-3]):(?P<minute>[0-5]\d)\b")


def parse_datetime(value: object, *, default_tz: tzinfo | None = None) -> datetime | None:
    """Parse an ISO timestamp; attach ``default_tz`` (UTC by default) if naive."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=default_tz or timezone.utc)
    return parsed


def resolve_relative_time(
    text: str, anchor: datetime, *, default_tz: tzinfo | None = None,
) -> tuple[datetime | None, str | None]:
    """Resolve one clear temporal expression against ``anchor``.

    Returns ``(datetime, basis)`` where basis is ``explicit`` or ``relative``.
    Returns ``(None, None)`` when there is no recognisable expression.
    Returns ``(None, "ambiguous")`` when more than one expression is present;
    the caller should keep the source-event timestamp rather than guess.
    """
    raw = str(text or "").strip()
    if not raw:
        return None, None
    tz = anchor.tzinfo or default_tz or timezone.utc
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=tz)

    matches: list[tuple[str, datetime]] = []

    iso = list(_ISO_RE.finditer(raw))
    for match in iso:
        try:
            dt = datetime(
                int(match["year"]), int(match["month"]), int(match["day"]),
                int(match["hour"] or 0), int(match["minute"] or 0), int(match["second"] or 0),
                tzinfo=_parse_offset(match["tz"], tz),
            )
        except ValueError:
            continue
        matches.append(("explicit", dt.astimezone(tz)))
    if matches:
        return _one(matches, raw, tz)

    for match in _MONTH_RE.finditer(raw):
        month = _MONTHS.get(match["month"].lower())
        if not month:
            continue
        try:
            dt = datetime(int(match["year"]), month, int(match["day"]), tzinfo=tz)
        except ValueError:
            continue
        matches.append(("explicit", dt))
    if matches:
        return _one(matches, raw, tz)

    for match in _DAY_WORD_RE.finditer(raw):
        delta = {"today": 0, "yesterday": -1, "tomorrow": 1}[match["word"].lower()]
        matches.append(("relative", datetime.combine(anchor.date() + timedelta(days=delta), datetime.min.time(), tzinfo=tz)))
    if matches:
        return _one(matches, raw, tz)

    for match in _PERIOD_RE.finditer(raw):
        direction = match["direction"].lower()
        unit = match["period"].lower()
        if unit == "week":
            dt = anchor + timedelta(weeks=1 if direction == "next" else -1)
        elif unit == "month":
            dt = _add_months(anchor, 1 if direction == "next" else -1)
        else:
            dt = _add_months(anchor, 12 if direction == "next" else -12)
        matches.append(("relative", _at_midnight(dt, tz)))
    if matches:
        return _one(matches, raw, tz)

    for match in _OFFSET_RE.finditer(raw):
        count = int(match["n1"] or match["n2"])
        unit = (match["unit1"] or match["unit2"]).lower()
        sign = -1 if match["ago"] else 1
        if unit == "week":
            dt = anchor + timedelta(weeks=sign * count)
        elif unit == "day":
            dt = anchor + timedelta(days=sign * count)
        elif unit == "month":
            dt = _add_months(anchor, sign * count)
        else:
            dt = _add_months(anchor, sign * 12 * count)
        matches.append(("relative", _at_midnight(dt, tz)))
    if matches:
        return _one(matches, raw, tz)

    for match in _WEEKDAY_RE.finditer(raw):
        target = _WEEKDAYS[match["weekday"].lower()]
        if match["direction"].lower() == "next":
            delta = (target - anchor.weekday()) % 7 or 7
        else:
            delta = -((anchor.weekday() - target) % 7 or 7)
        matches.append(("relative", datetime.combine(anchor.date() + timedelta(days=delta), datetime.min.time(), tzinfo=tz)))
    if matches:
        return _one(matches, raw, tz)

    if _NOW_RE.search(raw):
        return anchor, "relative"
    return None, None


def _one(matches: list[tuple[str, datetime]], raw: str, tz: tzinfo) -> tuple[datetime | None, str | None]:
    if len(matches) > 1:
        # The same date written twice should not be ambiguous; different dates are.
        unique = {(basis, dt.isoformat()) for basis, dt in matches}
        if len(unique) > 1:
            return None, "ambiguous"
    basis, date = matches[0]
    time_match = _TIME_RE.search(raw) or _TIME24_RE.search(raw)
    if time_match:
        hour = int(time_match["hour"])
        minute = int(time_match["minute"] or 0)
        if "ampm" in time_match.groupdict() and time_match["ampm"]:
            hour = hour % 12 + (12 if time_match["ampm"].lower() == "pm" else 0)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            date = date.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return date.astimezone(tz), basis


def _parse_offset(value: str | None, fallback: tzinfo) -> tzinfo:
    if not value:
        return fallback
    if value.upper() == "Z":
        return timezone.utc
    sign = 1 if value[0] == "+" else -1
    hours, minutes = value[1:].split(":")
    return timezone(sign * timedelta(hours=int(hours), minutes=int(minutes)))


def _at_midnight(value: datetime, tz: tzinfo) -> datetime:
    return datetime.combine(value.date(), datetime.min.time(), tzinfo=tz)


def _add_months(value: datetime, months: int) -> datetime:
    index = value.year * 12 + (value.month - 1) + months
    year, month_index = divmod(index, 12)
    month = month_index + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)
