#!/usr/bin/env python3
"""Offline NFL shadow replay. Never publishes data or changes forecast weights.

Run from repository root: PYTHONPATH=. python scripts/research_nfl_monte_carlo.py
Optional --games-csv PATH uses the same exact pinned bytes from disk.
"""
import argparse
import hashlib
import io
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd

from scripts.backtest_nfl_models import v1_predict
from src.nfl_v2_core import predict_hybrid_context_row

DATA_URL = "https://raw.githubusercontent.com/nflverse/nfldata/8227b1b1b2becd8314cfa127b93849a9c2b76d00/data/games.csv"
DATA_HASH = "b0f1435c8d6000c98a748e50632da854da3ab9441a53d87d4a6a61d362f9b969"
SEED = 20261219
DRAWS = 20000


def implied(odds):
    return 100 / (100 + odds) if odds > 0 else -odds / (100 - odds)


def get_rows(raw):
    if hashlib.sha256(raw).hexdigest() != DATA_HASH:
        raise ValueError("Unexpected source fingerprint; use the pinned nflverse snapshot")
    df = pd.read_csv(io.BytesIO(raw), low_memory=False).sort_values(
        ["season", "week", "gameday", "gametime"], na_position="last"
    )
    # Exclude run day itself. The latest eligible final in the frozen file is Dec 17.
    eligible = df[
        df.game_type.eq("REG") & df.season.ge(2024) & df.gameday.lt("2026-12-19")
        & df.home_score.notna() & df.away_score.notna()
    ]
    rows = []
    for _, g in eligible.iterrows():
        p, _, _ = predict_hybrid_context_row(df, g)
        hidden = g.copy()
        hidden[["home_qb_name", "away_qb_name"]] = None
        q, _, _ = predict_hybrid_context_row(df, hidden)
        v1 = v1_predict(df, g)
        valid = all(np.isfinite(v) and abs(v) >= 100 for v in (g.home_moneyline, g.away_moneyline))
        market_p = None
        if valid:
            a, b = implied(g.home_moneyline), implied(g.away_moneyline)
            market_p = a / (a + b)
        rows.append(dict(
            id=g.game_id, season=int(g.season), week=int(g.week), date=g.gameday,
            m=g.home_score - g.away_score, t=g.home_score + g.away_score,
            p=p["home_win_probability"], pm=p["margin"], pt=p["total"],
            q=q["home_win_probability"], qm=q["margin"], qt=q["total"],
            v1=v1["home_win_probability"], v1m=v1["margin"], v1t=v1["total"],
            bookp=market_p, bookm=g.spread_line, bookt=g.total_line,
        ))
    return rows


def probability(margins):
    return ((margins > 0).sum() + 0.5 * (margins == 0).sum()) / len(margins)


def with_bootstrap(rows):
    finished, dates = [], []
    batch, batch_dates, prior = [], [], None
    rng = np.random.default_rng(SEED)
    for r in rows:
        key = r["season"], r["week"]
        if key != prior:
            if prior is not None:
                finished.extend(batch)
                dates.extend(batch_dates)
            batch, batch_dates, prior = [], [], key
        batch.append([r["m"] - r["pm"], r["t"] - r["pt"], r["m"] - r["qm"], r["t"] - r["qt"]])
        batch_dates.append(r["date"])
        if len(finished) < 30:
            continue
        # Walk-forward by week. Fail rather than accidentally using a late/rescheduled
        # prior-week game on the same calendar date as, or after, the forecast target.
        if max(dates) >= r["date"]:
            raise ValueError(f"prior week does not precede target {r['id']}")
        h = np.asarray(finished)
        draws = h[rng.integers(len(h), size=DRAWS)]
        r["prior_n"] = len(h)
        for name, i, m, t in [("e", 0, r["pm"], r["pt"]), ("s", 2, r["qm"], r["qt"])]:
            # Primary production recreation (e); sensitivity without actual focal QB (s).
            # Observed paired residuals preserve joint tail behavior and correlation.
            margins, totals = m + draws[:, i], t + draws[:, i + 1]
            r[name + "p"] = probability(margins)
            r[name + "exact"] = probability(m + h[:, i])
            r[name + "m"] = float(np.median(margins))
            r[name + "t"] = float(np.median(totals))
            for y, values in [("m", margins), ("t", totals)]:
                for level in (50, 80, 95):
                    lower, upper = np.percentile(values, [(100 - level) / 2, (100 + level) / 2])
                    r[name + y + str(level)] = (bool(lower <= r[y] <= upper), float(upper - lower))
    return rows


def winning_stats(rows, key):
    # An actual tie supplies neither a home win nor an away win.
    y, p = zip(*[(r["m"] > 0, r[key]) for r in rows if r["m"] != 0])
    y = np.asarray(y, dtype=float)
    p = np.asarray(p).clip(1e-6, 1 - 1e-6)
    return dict(n=len(y), correct=int(((p >= .5) == y).sum()),
                accuracy=float(((p >= .5) == y).mean()),
                brier=float(((p - y)**2).mean()),
                log_loss=float((-y*np.log(p) - (1-y)*np.log1p(-p)).mean()))


def score_stats(rows, prefix):
    return {target + "_mae": float(np.mean([abs(r[prefix + target] - r[target]) for r in rows]))
            for target in ("m", "t")}


def game_lines(rows, target):
    graded = dict(win=0, loss=0, push=0, no_edge=0)
    for r in rows:
        if not np.isfinite(r["book" + target]):
            continue
        edge = r["p" + target] - r["book" + target]
        outcome = r[target] - r["book" + target]
        label = "no_edge" if edge == 0 else "push" if outcome == 0 else "win" if edge*outcome > 0 else "loss"
        graded[label] += 1
    return graded


def block_ci(rows, challenger, baseline):
    """Percentile CI across 5000 whole-week resamples of paired game errors."""
    groups = {}
    for r in rows:
        if r["m"] == 0:
            continue
        y = int(r["m"] > 0)
        p = np.array([r[challenger], r[baseline]]).clip(1e-6, 1-1e-6)
        sq = (p-y)**2
        ll = -y*np.log(p)-(1-y)*np.log1p(-p)
        groups.setdefault((r["season"], r["week"]), []).append([sq[0]-sq[1], ll[0]-ll[1], 1])
    grouped = np.array([np.sum(v, axis=0) for v in groups.values()])
    resamples = np.random.default_rng(90210).integers(len(grouped), size=(5000, len(grouped)))
    sums = grouped[resamples].sum(axis=1)
    return dict(zip(["brier_diff", "log_loss_diff"],
                    np.percentile(sums[:, :2] / sums[:, 2:], [2.5, 97.5], axis=0).T.tolist()))


def summarize(rows):
    assert all(r.get("prior_n", 0) >= 30 for r in rows), "Report only matched replay rows"
    book = [r for r in rows if r["bookp"] is not None and np.isfinite(r["bookm"]) and np.isfinite(r["bookt"])]
    report = dict(n_score=len(rows), ties=sum(r["m"] == 0 for r in rows),
                  first_date=rows[0]["date"], last_date=rows[-1]["date"],
                  residual_pool=[rows[0]["prior_n"], rows[-1]["prior_n"]],
                  legacy_v1={**winning_stats(rows, "v1"), **score_stats(rows, "v1")})
    for name, baseline, candidate in [("production", "p", "e"), ("qb_hidden_sensitivity", "q", "s")]:
        report[name] = {
            "direct": {**winning_stats(rows, baseline), **score_stats(rows, baseline)},
            "monte_carlo": {**winning_stats(rows, candidate + "p"), **score_stats(rows, candidate)},
            "exact_empirical_win": winning_stats(rows, candidate + "exact"),
            "mc_paired_week_ci95": block_ci(rows, candidate + "p", baseline),
            "max_absolute_mc_vs_exact_p": max(abs(r[candidate+"p"] - r[candidate+"exact"]) for r in rows),
            "intervals": {f"{target}{level}": {
                "coverage": float(np.mean([r[candidate + target + str(level)][0] for r in rows])),
                "average_width": float(np.mean([r[candidate + target + str(level)][1] for r in rows])),
            } for target in ("m", "t") for level in (50, 80, 95)},
        }
    if book:
        report["market_matched"] = {
            "n_score": len(book),
            "source": "Historical nflverse paired moneylines/lines: quote timestamp unavailable",
            "no_vig_market": {**winning_stats(book, "bookp"), **score_stats(book, "book")},
            "production": {**winning_stats(book, "p"), **score_stats(book, "p")},
            "monte_carlo": {**winning_stats(book, "ep"), **score_stats(book, "e")},
            "production_ats": game_lines(book, "m"),
            "production_totals": game_lines(book, "t"),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-csv", type=argparse.FileType("rb"))
    args = parser.parse_args()
    if args.games_csv:
        raw = args.games_csv.read()
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            raw = response.read()
    rows = with_bootstrap(get_rows(raw))
    print(json.dumps(dict(
        source=DATA_URL, sha256=DATA_HASH, seed=SEED, draws=DRAWS,
        primary_2026=summarize([r for r in rows if r["season"] == 2026]),
        prior_2025=summarize([r for r in rows if r["season"] == 2025]),
        weeks_5_plus_2026=summarize([r for r in rows if r["season"] == 2026 and r["week"] >= 5]),
    ), indent=2))


if __name__ == "__main__":
    main()
