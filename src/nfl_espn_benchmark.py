"""Strict, read-only NFL odds benchmark from ESPN's dated scoreboard.

This supplement is never consumed by the forecast model or Daily Strategy.
ESPN's field named close is populated before kickoff. It is recorded only as
what ESPN displayed when retrieved, not an exchange timestamp or true close.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import math
from zoneinfo import ZoneInfo

import requests

from src.espn_market_odds import ESPN_SCOREBOARD

CHICAGO = ZoneInfo("America/Chicago")


def _instant(value):
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def _name(value):
    return " ".join(str(value or "").casefold().split())


def _scalar(value, prefixes=()):
    if value is None or isinstance(value, bool):
        return None
    value = str(value).strip().replace("\N{MINUS SIGN}", "-")
    if value[:1].lower() in prefixes:
        value = value[1:].strip()
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def _american(value):
    x = _scalar(value)
    return int(x) if x is not None and x.is_integer() and abs(x) >= 100 else None


def fetch_nfl_scoreboard(local_date):
    """Fetch one Chicago slate, returning payload and actual retrieval time."""
    day = date.fromisoformat(local_date)
    response = requests.get(
        ESPN_SCOREBOARD["nfl"], params={"dates": day.strftime("%Y%m%d")},
        timeout=8, headers={"User-Agent": "SportsModelHub/1.0"},
    )
    response.raise_for_status()
    return response.json(), datetime.now(timezone.utc)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _closed(odds, market, side):
    return _dict(_dict(_dict(odds.get(market)).get(side)).get("close"))


def _sportsbook_quotes(odds):
    result = {}
    for market, parent, keys, line_prefixes in (
        ("moneyline", "moneyline", ("home", "away"), ()),
        ("spread", "pointSpread", ("home", "away"), ()),
        ("total", "total", ("over", "under"), ("o", "u")),
    ):
        pair = [_closed(odds, parent, key) for key in keys]
        prices = [_american(q.get("odds")) for q in pair]
        if None in prices:
            continue
        values = [{"price": x} for x in prices]
        if market != "moneyline":
            lines = [_scalar(q.get("line"), line_prefixes) for q in pair]
            if None in lines or any(abs(x * 2 - round(x * 2)) > 1e-8 for x in lines):
                continue
            if market == "spread" and (abs(sum(lines)) > 1e-8 or max(map(abs, lines)) > 75):
                continue
            if market == "total" and (lines[0] != lines[1] or not 0 < lines[0] <= 200):
                continue
            values = [{"line": x, "price": y} for x, y in zip(lines, prices)]
        result[market] = dict(zip(keys, values))
    return result


def find_scheduled_benchmark(payload, retrieved_at, local_date, home, away, kickoff):
    """Require one exact scheduled home/away/date/kickoff match and explicit DK."""
    tip = _instant(kickoff)
    if (tip is None or not isinstance(retrieved_at, datetime) or retrieved_at.tzinfo is None or not retrieved_at < tip
            or tip.astimezone(CHICAGO).date().isoformat() != local_date):
        return None

    matches = []
    for event in _list(_dict(payload).get("events")):
        event = _dict(event)
        state = _dict(_dict(event.get("status")).get("type"))
        if (
            state.get("name") != "STATUS_SCHEDULED" or state.get("state") != "pre"
            or state.get("completed") is not False or not event.get("id")
            or _instant(event.get("date")) != tip
        ):
            continue
        for competition in _list(event.get("competitions")):
            comp = _dict(competition)
            if comp.get("date") and _instant(comp["date"]) != tip:
                continue
            teams = {
                r.get("homeAway"): _name(_dict(r.get("team")).get("displayName"))
                for v in _list(comp.get("competitors")) if (r := _dict(v))
            }
            if (teams.get("home"), teams.get("away")) != (_name(home), _name(away)):
                continue
            matches.append((event, comp))
    if len(matches) != 1:
        return None
    event, comp = matches[0]
    candidates = []
    for odd in _list(comp.get("odds")):
        odd = _dict(odd)
        provider = _dict(odd.get("provider"))
        names = {_name(provider.get(key)) for key in ("name", "displayName")}
        # The verified ESPN DraftKings provider advertises id 100, with an
        # explicit DK name. Never fall back to the first provider.
        if str(provider.get("id")) == "100" and "draftkings" in names:
            candidates.append(odd)
    if len(candidates) != 1:
        return None
    markets = _sportsbook_quotes(candidates[0])
    if not markets:
        return None
    return {
        "source": "ESPN scoreboard",
        "sportsbook": "DraftKings",
        "source_event_id": str(event["id"]),
        "local_date": local_date,
        "kickoff_utc": tip.astimezone(timezone.utc).isoformat(),
        "retrieved_at_utc": retrieved_at.astimezone(timezone.utc).isoformat(),
        "timestamp_kind": "feed_retrieval",
        "book_quote_time_verified": False,
        "closing_line_verified": False,
        "benchmark_only": True,
        "markets": markets,
    }
