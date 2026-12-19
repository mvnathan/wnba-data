#!/usr/bin/env python3
"""Read-only issued NFL pregame replay, with an archive-only residual warmup.

Run with PYTHONPATH=. python scripts/research_nfl_issued_replay.py. Quote time
is unverified, and the earliest qualifying archived forecast is not necessarily
the first-ever forecast. Do not infer betting results or closing-line value.
"""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from scripts.research_nfl_monte_carlo import (
    DATA_HASH, DATA_URL, DRAWS, SEED, block_ci, implied, probability, score_stats, winning_stats,
)

ARCHIVE = (
    "https://api.github.com/repos/mvnathan/wnba-data/commits?path=docs/nfl-latest.json"
    "&per_page=100&since=2026-09-01T00%3A00%3A00Z&until=2026-12-19T18%3A15%3A00Z"
)
SNAPSHOT = "https://raw.githubusercontent.com/mvnathan/wnba-data/{}/docs/nfl-latest.json"


def download(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "NFL pregame archive audit"}), timeout=15) as resp:
                return resp.read()
        except (OSError, TimeoutError):
            if attempt == 2:
                raise


def load_archived_finals():
    import hashlib
    with ThreadPoolExecutor() as pool:
        raw_commits, games = pool.map(download, [ARCHIVE, DATA_URL])
    if hashlib.sha256(games).hexdigest() != DATA_HASH:
        raise ValueError("Unexpected nflverse fingerprint")
    commits = json.loads(raw_commits)
    if not isinstance(commits, list) or not commits or len(commits) == 100:
        raise ValueError("Invalid or truncated archive index")
    df = pd.read_csv(io.BytesIO(games), low_memory=False)
    actual = {g.game_id: g for g in df[
        df.season.eq(2026) & df.game_type.eq("REG") & df.gameday.lt("2026-12-19")
        & df.home_score.notna() & df.away_score.notna()
    ].itertuples()}

    def archive_one(commit):
        sha = commit["sha"]
        published = pd.Timestamp(commit["commit"]["committer"]["date"])
        d = json.loads(download(SNAPSHOT.format(sha)))
        if d.get("model_version") != "nfl-v2":
            return []
        generated = pd.Timestamp(d["generated_at_utc"])
        observed = max(published, generated)
        out = []
        for game in d["games"]:
            gid = game.get("game_id")
            if gid not in actual or not game.get("game_date_utc") or game.get("status_state") not in (None, "pre"):
                continue
            kickoff = pd.Timestamp(game["game_date_utc"])
            if observed >= kickoff:
                continue
            g = actual[gid]
            source_home, source_away = game.get("market_home_moneyline"), game.get("market_away_moneyline")
            book = None
            if source_home is not None and source_away is not None and min(abs(source_home), abs(source_away)) >= 100:
                p, q = implied(source_home), implied(source_away)
                book = p / (p + q)
            spread, total = game.get("market_home_spread"), game.get("market_total")
            # The archive labels home handicap; flip to neutral margin convention.
            out.append(dict(id=gid, season=int(g.season), week=int(g.week), date=g.gameday,
                            observed=observed, kickoff=kickoff, sha=sha,
                            m=g.result, t=g.total,
                            p=game["home_win_probability"], pm=game["predicted_margin"],
                            pt=game["predicted_total"], bookp=book,
                            bookm=-spread if spread is not None else np.nan,
                            bookt=total if total is not None else np.nan))
        return out

    first = {}
    with ThreadPoolExecutor(max_workers=15) as pool:
        for batch in pool.map(archive_one, commits):
            for row in batch:
                gid = row["id"]
                if gid not in first or (row["observed"], row["sha"]) < (first[gid]["observed"], first[gid]["sha"]):
                    first[gid] = row
    rows = sorted(first.values(), key=lambda r: (r["season"], r["week"], r["date"], r["id"]))
    return rows, len(actual), len(commits)


def replay(rows):
    rng = np.random.default_rng(SEED)
    completed_buffer = pd.Timedelta(hours=24)
    matched = []
    for row in rows:
        past = [r for r in rows if r["week"] < row["week"]
                and r["kickoff"] + completed_buffer < row["observed"]]
        if len(past) < 30:
            continue
        samples = np.array([(r["m"] - r["pm"], r["t"] - r["pt"]) for r in past])
        draws = samples[rng.integers(len(samples), size=DRAWS)]
        row["ep"] = probability(row["pm"] + draws[:, 0])
        row["eexact"] = probability(row["pm"] + samples[:, 0])
        row["em"] = float(np.median(row["pm"] + draws[:, 0]))
        row["et"] = float(np.median(row["pt"] + draws[:, 1]))
        row["prior_n"] = len(past)
        for target, vals in [("m", row["pm"] + draws[:, 0]), ("t", row["pt"] + draws[:, 1])]:
            for level in (50, 80, 95):
                lo, hi = np.percentile(vals, [(100-level)/2, (100+level)/2])
                row[f"{target}{level}"] = [lo <= row[target] <= hi, hi-lo]
        matched.append(row)
    return matched


def summary(rows):
    book = [r for r in rows if r["bookp"] is not None and np.isfinite(r["bookm"]) and np.isfinite(r["bookt"])]
    return dict(n_scores=len(rows), first_game_date=rows[0]["date"], last_game_date=rows[-1]["date"],
                direct={**winning_stats(rows, "p"), **score_stats(rows, "p")},
                median_lead_hours=float(np.median([(r["kickoff"]-r["observed"]).total_seconds()/3600 for r in rows])),
                market_n_scores=len(book),
                market={**winning_stats(book, "bookp"), **score_stats(book, "book")} if book else None)


def main():
    all_rows, season_finals, commits = load_archived_finals()
    subset = replay(all_rows)
    print(json.dumps(dict(
        commits=commits, season_finals=season_finals,
        issued_full=summary(all_rows), matched_archive_only=dict(**summary(subset),
            mc={**winning_stats(subset, "ep"), **score_stats(subset, "e")},
            exact_empirical=winning_stats(subset, "eexact"), ci95=block_ci(subset, "ep", "p"),
            residual_counts=[min(r["prior_n"] for r in subset), max(r["prior_n"] for r in subset)],
            interval_summary={f"{target}{level}": np.mean([r[f"{target}{level}"] for r in subset], axis=0).tolist()
                              for target in ("m", "t") for level in (50, 80, 95)})), indent=2))


if __name__ == "__main__":
    main()
