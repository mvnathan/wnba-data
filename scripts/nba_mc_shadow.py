#!/usr/bin/env python3
"""Walk-forward NBA residual simulation: standalone shadow audit, never publishes."""
import argparse
import json
import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

CHICAGO = ZoneInfo("America/Chicago")
SEASON = "2026-10-20"
SEED = 824617
TRIALS = 20000
MIN_HISTORY = 30
SETTLEMENT_BUFFER = timedelta(hours=24)


def dt(value):
    x = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if x.tzinfo is None:
        raise ValueError("Timestamp requires time zone")
    return x


def publication_map():
    s = subprocess.check_output(
        ["git", "log", "--format=%h%x09%cI", "--abbrev=8", "--", "docs/nba-latest.json"],
        text=True,
    )
    return dict(line.split("\t", 1) for line in s.splitlines())


def prepared(archive, commits, cutoff):
    out, exclusions = [], {}
    seen = set()
    def skip(reason):
        exclusions[reason] = exclusions.get(reason, 0) + 1
    for game in archive["games"]:
        try:
            tip = dt(game["game_date_utc"])
            day = tip.astimezone(CHICAGO).date().isoformat()
            if day < SEASON or tip >= cutoff:
                skip("outside evaluation period")
                continue
            g = dict(game)
            gid = str(g["game_id"])
            if gid in seen:
                raise ValueError(f"Duplicate game {gid}")
            seen.add(gid)
            pub = dt(commits[g["prediction_commit"]])
            issue = max(dt(g["prediction_issued_at"]), pub)
            if issue >= tip:
                skip("not committed before tip")
                continue
            model = np.array([g["predicted_margin"], g["predicted_total"]], dtype=float)
            actual = np.array([g["actual_margin"], g["actual_total"]], dtype=float)
            p = float(g["home_win_probability"])
            hs, av = float(g["actual_home_score"]), float(g["actual_away_score"])
            if not np.isfinite(np.r_[model, actual, p, hs, av]).all() or not 0 <= p <= 1 or min(hs,av) < 0 or hs == av or not np.allclose(actual, [hs-av, hs+av]):
                skip("invalid model or final score")
                continue
        except KeyError:
            skip("missing publication or prediction data")
            continue
        out.append((g, tip, day, issue, model, actual, p))
    return out, exclusions


def settled_pool(rows, issued, settlement_buffer=SETTLEMENT_BUFFER):
    # No final-at timestamp in this artifact. Buffer all residuals by 24h
    # after scheduled tip and require a preceding Chicago game date.
    own, _, day, issue, _, _, _ = issued
    return np.array([
        actual - model for g, tip, hist_day, _, model, actual, _ in rows
        if g["game_id"] != own["game_id"] and hist_day < day
        and tip + settlement_buffer < issue
    ]).reshape(-1, 2)


def forecast(model, pool, rng, trials=TRIALS):
    population = model + pool
    # One index per draw selects both residuals together.
    sampled = population[rng.integers(len(population), size=trials)]
    return population, sampled


def outputs(x, q=(.05,.95)):
    # The tie case is split rather than treating a simulated zero as an NBA final tie.
    p = np.mean((x[:,0]>1e-9) + .5*(np.abs(x[:,0])<=1e-9))
    return float(p), np.quantile(x,q,axis=0)


def cal_stats(prob, y):
    prob,y=np.array(prob),np.array(y)
    safe = prob.clip(1e-6, 1 - 1e-6)
    tables=[]
    for i in range(5):
        mask=(prob>=i/5) & ((prob<(i+1)/5) if i<4 else prob<=1)
        if mask.any():
            tables.append(dict(low=i/5,n=int(mask.sum()),mean=float(prob[mask].mean()),observed=float(y[mask].mean())))
    return dict(brier=float(np.mean((prob-y)**2)),
                log_loss=float(np.mean(-y*np.log(safe)-(1-y)*np.log(1-safe))),
                winner_accuracy=float(np.mean((prob>=.5)==y)),
                winner_correct=int(((prob>=.5)==y).sum()),
                calibration_gap=float(prob.mean()-y.mean()),
                ece_5=float(sum(x["n"]*abs(x["mean"]-x["observed"]) for x in tables)/len(y)),
                reliability=tables)


def point_stats(p, a):
    e=np.array(p)-np.array(a)
    return dict(n=len(e),mae=np.abs(e).mean(axis=0).tolist(),bias=e.mean(axis=0).tolist())


def paired_ci(days, delta):
    block = np.unique(days)
    idx=[np.flatnonzero(days==d) for d in block]
    rng=np.random.default_rng(SEED+1)
    means=[delta[np.concatenate([idx[i] for i in rng.integers(len(idx),size=len(idx))])].mean() for _ in range(4000)]
    return np.quantile(means,[.025,.975]).tolist()


def audit(archive, commits, cutoff, settlement_buffer=SETTLEMENT_BUFFER):
    rows, exclusions = prepared(archive, commits, cutoff)
    rows.sort(key=lambda row:(row[1],str(row[0]["game_id"])))
    rng=np.random.default_rng(SEED)
    tests=[]
    warm=0
    for r in rows:
        g, _, day, _, model, actual, p = r
        pool=settled_pool(rows, r, settlement_buffer)
        if len(pool)<MIN_HISTORY:
            warm+=1
            continue
        exact,mc=forecast(model,pool,rng)
        pa,qa=outputs(exact)
        pm,qm=outputs(mc)
        tests.append(dict(g=g, day=day, p=[p,pa,pm], intervals=[qa,qm], actual=actual, model=model,
                          bias_corrected=model+np.median(pool,axis=0), history=len(pool),
                          correlation=np.corrcoef(pool.T)[0,1] if np.all(np.std(pool,axis=0)>0) else 0))
    if not tests:
        raise ValueError("No eligible rows after warm-up")
    p=np.array([r["p"] for r in tests])
    model=np.array([r["model"] for r in tests])
    actual=np.array([r["actual"] for r in tests])
    adj=np.array([r["bias_corrected"] for r in tests])
    y=(actual[:,0]>0).astype(int)
    days=np.array([r["day"] for r in tests])
    iv=np.array([r["intervals"] for r in tests])
    a=actual[:,None,:]
    cov=(a>=iv[:,:,0,:]) & (a<=iv[:,:,1,:])
    mkt={}
    for i,k in enumerate(("market_home_spread","market_total")):
        paired=[j for j,r in enumerate(tests) if r["g"][k] is not None]
        if not paired:
            continue
        quotes=np.asarray([tests[j]["g"][k] for j in paired],dtype=float) * (-1 if i==0 else 1)
        aa=actual[paired,i]
        mkt[k]=dict(n=len(paired),market_mae=float(np.abs(quotes-aa).mean()),
                    raw_mae=float(np.abs(model[paired,i]-aa).mean()),
                    shifted_mae=float(np.abs(adj[paired,i]-aa).mean()))
    d_brier=(p[:,1]-y)**2-(p[:,0]-y)**2
    base_all=cal_stats([r[-1] for r in rows],[int(r[-2][0]>0) for r in rows])
    return dict(as_of=cutoff.isoformat(),archive_generated=archive.get("generated_at_utc"),archive_rows=len(archive["games"]),
                season_start=SEASON,settlement_buffer_hours=settlement_buffer.total_seconds()/3600,eligible=len(rows),exclusions=exclusions,history_warmup=warm,n=len(tests),dates=len(np.unique(days)),
                first=days[0],last=days[-1],history=[tests[0]["history"],tests[-1]["history"]],seed=SEED,trials=TRIALS,
                base_all=base_all,probability={k:cal_stats(p[:,i],y) for i,k in enumerate(("raw","analytic","mc"))},
                analytic_minus_raw_brier_ci95=paired_ci(days,d_brier),
                mc_minus_analytic_probability_mean_absolute=float(np.mean(abs(p[:,2]-p[:,1]))),
                coverage90=cov.mean(axis=0).tolist(),joint_coverage90=cov.all(axis=2).mean(axis=0).tolist(),
                width90=(iv[:,:,1,:]-iv[:,:,0,:]).mean(axis=0).tolist(),
                paired_residual_total_margin_corr_median=float(np.median([r["correlation"] for r in tests])),
                point_order=["margin","total"],unchanged_point=point_stats(model,actual),
                separate_median_bias_correction=point_stats(adj,actual),market_overlap=mkt)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,default=Path("docs/nba-performance.json"))
    ap.add_argument("--commit-map",type=Path,help="Optional JSON object {short commit: UTC committer date}; otherwise derive from git log.")
    ap.add_argument("--as-of",help="Explicit ISO cutoff at or before the pulled archive generation time. Defaults to archive generation.")
    ap.add_argument("--settlement-buffer-hours",type=int,default=24,help="Minimum hours after scheduled tip to use a residual; increase for sensitivity.")
    args=ap.parse_args()
    if args.settlement_buffer_hours < 24: ap.error("Settlement buffer must be at least 24 hours.")
    archive=json.loads(args.archive.read_text())
    commits=json.loads(args.commit_map.read_text()) if args.commit_map else publication_map()
    cutoff=dt(args.as_of or archive["generated_at_utc"])
    print(json.dumps(audit(archive,commits,cutoff,timedelta(hours=args.settlement_buffer_hours)),indent=2,allow_nan=False))
