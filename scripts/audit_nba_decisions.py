#!/usr/bin/env python3
"""Offline, read-only NBA audit. Never alters production forecasts or places wagers.

Uses Git commit time as a publication proxy, not a claim of user-visible time.
The last observed pre-tip quote is not a closing line. Exact historical spread
and total ROI stays unavailable where the archive did not retain the juice.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
from zoneinfo import ZoneInfo

SOURCE = "docs/nba-latest.json"
RESULTS = "docs/nba-performance.json"
TZ = ZoneInfo("America/Chicago")


def instant(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else None
    except (TypeError, ValueError):
        return None


def number(value):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def decimal(value):
    value = number(value)
    if value is None or abs(value) < 100:
        return None
    return 1 + (value / 100 if value > 0 else 100 / abs(value))


def avg(values):
    values = list(values)
    return mean(values) if values else None


def game_key(row):
    return str(row.get("game_id") or "")


def select(rows, tip, as_of, max_quote_age_minutes=None, require_pair=False):
    """Return strictly pretip archived rows; quote age is capture age only."""
    selected = []
    for item in rows:
        if not item["issued"] <= item["committed"] <= as_of or item["committed"] >= tip:
            continue
        state = str(item["game"].get("status") or "").strip().lower()
        if state and state not in {"scheduled", "pre-game", "pregame", "status_scheduled", "status_pre_game"}:
            continue
        if require_pair:
            row = item["game"]
            if not row.get("market_bookmaker") or not all(
                decimal(row.get(f"market_{side}_moneyline")) for side in ("home", "away")
            ):
                continue
            captured = instant(row.get("market_observed_at") or row.get("market_updated_at"))
            if captured is None or captured > item["committed"]:
                continue
            if max_quote_age_minutes is not None and as_of - captured > timedelta(minutes=max_quote_age_minutes):
                continue
        selected.append(item)
    return sorted(selected, key=lambda row: (row["committed"], row["issued"], row["sha"]))


def meets_terms(kind, side, line, limit, price, minimum_price):
    """A rule passes only when BOTH that side's exact line and price qualify.

    Each separately allowed line/price pair should be tested separately.
    American prices are compared after conversion to decimal profit.
    """
    offer, minimum = decimal(price), decimal(minimum_price)
    if offer is None or minimum is None or offer < minimum:
        return False
    if kind == "moneyline":
        return side in {"home", "away"}
    line, limit = number(line), number(limit)
    if line is None or limit is None:
        return False
    if kind == "spread":
        return side in {"home", "away"} and line >= limit
    if kind == "total":
        return (side == "over" and line <= limit) or (side == "under" and line >= limit)
    return False


def score_pair(p, result, offered_home, offered_away):
    dh, da = decimal(offered_home), decimal(offered_away)
    if p is None or not 0 <= p <= 1 or dh is None or da is None:
        return None
    fair = (1 / dh) / ((1 / dh) + (1 / da))
    return (p - result) ** 2, (fair - result) ** 2


def forecast_scores(records, total_offset):
    """Same-game comparison; winner baseline is no-vig market only where quoted."""
    records = list(records)
    base, total, spread, books, total_bench, spread_bench = [], [], [], [], [], []
    for a, g in records:
        p, m, t = [number(g.get(k)) for k in ("home_win_probability", "predicted_margin", "predicted_total")]
        actual_margin, actual_total = number(a.get("actual_margin")), number(a.get("actual_total"))
        if actual_margin is not None and p is not None and 0 <= p <= 1:
            home = int(actual_margin > 0)
            base.append((int((p >= .5) == bool(home)), (p - home) ** 2))
            pair = score_pair(p, home, g.get("market_home_moneyline"), g.get("market_away_moneyline"))
            if pair is not None:
                books.append(pair)
        if actual_margin is not None and m is not None:
            spread.append(abs(m - actual_margin))
            line = number(g.get("market_home_spread"))
            if line is not None:
                spread_bench.append((abs(m - actual_margin), abs(-line - actual_margin)))
        if actual_total is not None and t is not None:
            total.append((abs(t - actual_total), t - actual_total, abs(t + total_offset - actual_total)))
            line = number(g.get("market_total"))
            if line is not None:
                total_bench.append((abs(t-actual_total),abs(line-actual_total),abs(t+total_offset-actual_total)))
    return {
        "n": len(records),
        "winner": {"n": len(base), "accuracy": avg(x[0] for x in base), "brier": avg(x[1] for x in base)},
        "margin_mae": avg(spread),
        "total_mae": avg(x[0] for x in total),
        "total_model_minus_final_mean": avg(x[1] for x in total),
        "total_shadow_mae": avg(x[2] for x in total),
        "matched_market_winner": {"n": len(books), "model_brier": avg(x[0] for x in books), "market_brier": avg(x[1] for x in books)},
        "matched_market_margin": {"n": len(spread_bench), "model_mae": avg(x[0] for x in spread_bench), "market_mae": avg(x[1] for x in spread_bench)},
        "matched_market_total": {"n": len(total_bench), "model_mae": avg(x[0] for x in total_bench), "market_mae": avg(x[1] for x in total_bench), "shadow_mae": avg(x[2] for x in total_bench)},
    }


def market_result(actual, row, kind, threshold):
    """Grade exact archived quote prices; do not impute -110 or fill missing lines."""
    if kind == "spread":
        line, other, prediction, outcome = (
            number(row.get("market_home_spread")), number(row.get("market_away_spread")),
            number(row.get("predicted_margin")), number(actual.get("actual_margin")),
        )
        sides = ("home", "away")
        comparable = line is not None and other is not None and abs(line + other) < 1e-6
        sign = 1
    elif kind == "total":
        line, other, prediction, outcome = (
            number(row.get("market_total")), number(row.get("market_under_total")),
            number(row.get("predicted_total")), number(actual.get("actual_total")),
        )
        sides = ("over", "under")
        comparable = line is not None and other is not None and abs(line - other) < 1e-6
        sign = -1
    else:
        return None
    if line is None or prediction is None or outcome is None:
        return None
    edge = prediction + sign * line
    if abs(edge) < threshold:
        return None
    side = 0 if edge > 0 else 1
    field = "market_" + sides[side] + ("_spread_price" if kind == "spread" else "_total_price")
    odds = decimal(row.get(field)) if comparable else None
    final_edge = outcome + sign * line
    status = "push" if final_edge == 0 else ("win" if ((final_edge > 0) == (side == 0)) else "loss")
    net = None if odds is None else (0.0 if status == "push" else odds - 1 if status == "win" else -1.0)
    return status, net


def flat_market(records, kind, threshold):
    grades = [market_result(a, g, kind, threshold) for a, g in records]
    grades = [item for item in grades if item is not None]
    return {
        "edge_points_rule": threshold,
        **{k: sum(x[0] == k for x in grades) for k in ("win", "loss", "push")},
        "n_with_exact_juice": sum(x[1] is not None for x in grades),
        "flat_unit_net_per_graded_priced_play": avg(x[1] for x in grades if x[1] is not None),
    }


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def archive(repo, ref, not_before):
    log = git(repo, "log", "--first-parent", "--format=%H%x09%cI", "--since=" + not_before, ref, "--", SOURCE)
    found = defaultdict(list)
    count = 0
    incomplete = 0
    for line in log.splitlines():
        sha, published = line.split("\t", 1)
        try:
            pack = json.loads(git(repo, "show", f"{sha}:{SOURCE}"))
        except (subprocess.CalledProcessError, ValueError):
            incomplete += 1
            continue
        issued, committed = instant(pack.get("generated_at_utc")), instant(published)
        if issued is None or committed is None or issued > committed:
            incomplete += 1
            continue
        count += 1
        for g in pack.get("games", []):
            if game_key(g) and g.get("decision_eligible") is True:
                found[game_key(g)].append({"game": g, "issued": issued, "committed": committed, "sha": sha})
    return found, count, incomplete


def build_report(finals, found, since, until, total_offset, cutoff_minutes, max_age):
    first, first_priced, late, fixed = [], [], [], []
    deltas, late_lags, close_window = [], [], 0
    schedule_matches = 0
    for a in finals:
        tip = instant(a.get("game_date_utc"))
        if tip is None:
            continue
        day = tip.astimezone(TZ).date().isoformat()
        if not since <= day <= until:
            continue
        schedule_matches += 1
        same = [r for r in found.get(game_key(a), []) if instant(r["game"].get("date")) == tip]
        pre = select(same, tip, tip)
        if pre:
            open_g = dict(pre[0]["game"])
            # Base winner/margin/total evaluation is not an odds timing comparison.
            open_g = {k: v for k, v in open_g.items() if not k.startswith("market_")}
            first.append((a, open_g))
        priced = select(same, tip, tip, require_pair=True)
        if priced:
            entry, last = priced[0], priced[-1]
            first_priced.append((a, entry["game"]))
            late.append((a, last["game"]))
            lag = (tip - last["committed"]).total_seconds() / 60
            late_lags.append(lag)
            close_window += lag <= 30
            if entry is not last and entry["game"].get("market_bookmaker") == last["game"].get("market_bookmaker"):
                em, lm = [number(k["game"].get("market_home_spread")) for k in (entry, last)]
                et, lt = [number(k["game"].get("market_total")) for k in (entry, last)]
                deltas.append((None if em is None or lm is None else abs(lm - em),
                               None if et is None or lt is None else abs(lt - et)))
        decision = tip - timedelta(minutes=cutoff_minutes)
        available = select(same, tip, decision, max_age, require_pair=True)
        if available:
            fixed.append((a, available[-1]["game"]))
    return {
        "window_chicago": [since, until],
        "finals_in_artifact": schedule_matches,
        "first_strictly_pretip_forecast": forecast_scores(first, total_offset),
        "first_pretip_with_paired_quote": forecast_scores(first_priced, total_offset),
        "last_observed_pretip_with_paired_quote_not_closing": forecast_scores(late, total_offset),
        "last_median_minutes_before_tip": median(late_lags) if late_lags else None,
        "last_within_30_minutes_of_tip": close_window,
        "same_book_observed_movement_not_clv": {
            "n_pairs": len(deltas),
            "mean_abs_home_spread_points": avg(x[0] for x in deltas if x[0] is not None),
            "mean_abs_total_points": avg(x[1] for x in deltas if x[1] is not None),
        },
        "fixed_horizon": {
            "minutes_before_tip": cutoff_minutes,
            "max_quote_capture_age_minutes": max_age,
            **forecast_scores(fixed, total_offset),
            "spread": flat_market(fixed, "spread", 4),
            "total": flat_market(fixed, "total", 6),
        },
        "closing_line_status": "not available; historical captures are not closing",
        "candidate_total_offset": total_offset,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--since", required=True)
    ap.add_argument("--until", required=True)
    ap.add_argument("--cutoff-minutes", type=int, default=120)
    ap.add_argument("--max-quote-age-minutes", type=int, default=180)
    ap.add_argument("--total-offset", type=float, default=0.0)
    args = ap.parse_args()
    since, until = (datetime.strptime(x, "%Y-%m-%d").date() for x in (args.since, args.until))
    if since > until or args.cutoff_minutes < 0 or args.max_quote_age_minutes < 0 or not math.isfinite(args.total_offset):
        ap.error("invalid date range or rule")
    ref = git(args.repo, "rev-parse", "--verify", args.ref).strip()
    outcomes = json.loads(git(args.repo, "show", f"{ref}:{RESULTS}"))
    found, count, skipped = archive(args.repo, ref, (since - timedelta(days=4)).isoformat())
    report = build_report(outcomes["games"], found, since.isoformat(), until.isoformat(),
                          args.total_offset, args.cutoff_minutes, args.max_quote_age_minutes)
    print(json.dumps({"git_ref":ref,"archive_snapshots":count,"invalid_snapshots_skipped":skipped,**report},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
