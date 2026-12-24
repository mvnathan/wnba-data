#!/usr/bin/env python3
"""Weather-only total-score residual candidate; never changes production forecasts."""
from __future__ import annotations
import argparse, json, math
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import urllib.parse, urllib.request
import numpy as np
import pandas as pd
from src.nfl_v2_core import predict_hybrid_context_row

GAMES="https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
ROOT=Path(__file__).resolve().parents[1]
STADIUMS=ROOT/"config/nfl_weather_stadiums.json"
REPORT=ROOT/"data/nfl-weather-validation.json"
LATEST=ROOT/"docs/nfl-weather-latest.json"
FEATURES=("indoor", "wind_above_10mph_per_10", "cold_below_40f_per_20", "heat_above_85f_per_15")
TRAIN=(2021,2022,2023,2024)
HOLDOUT=(2025,2026)
RIDGE=40
CAP=6.0

def number(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def features(roof,wind,temp):
    roof=str(roof).strip().lower()
    if roof in ("dome","closed"): return np.array([1.,0.,0.,0.])
    if roof not in ("outdoors","open"): return None
    wind,temp=number(wind),number(temp)
    if wind is None or temp is None or not 0<=wind<=80 or not -40<=temp<=125: return None
    return np.array([0.,max(0,wind-10)/10,max(0,40-temp)/20,max(0,temp-85)/15])

def correction(x,fit):
    if x is None: return 0.
    return float(np.clip((x-np.asarray(fit["center"]))@np.asarray(fit["coefficients"]),-CAP,CAP))

def validation(df):
    data=[]
    active=df[(df.game_type=="REG")&df.season.isin(TRAIN+HOLDOUT)&df.home_score.notna()&df.away_score.notna()]
    for _,r in active.iterrows():
        pred,_,_=predict_hybrid_context_row(df,r)
        data.append({"season":int(r.season),"week":int(r.week),"game_id":str(r.game_id),"roof":str(r.roof),
                     "x":features(r.roof,r.wind,r.temp),"base":float(pred["total"]),"actual":float(r.home_score+r.away_score)})
    train=[r for r in data if r["season"] in TRAIN and r["x"] is not None]
    X=np.stack([r["x"] for r in train]); center=X.mean(axis=0); X=X-center
    y=np.array([r["actual"]-r["base"] for r in train])
    beta=np.linalg.solve(X.T@X+RIDGE*np.eye(len(FEATURES)),X.T@(y-y.mean()))
    fit={"features":list(FEATURES),"center":center.tolist(),"coefficients":beta.tolist(),"ridge":RIDGE,"cap_points":CAP,"training_n":len(train)}
    hold=[r for r in data if r["season"] in HOLDOUT]
    for r in hold:r["candidate"]=r["base"]+correction(r["x"],fit)
    def summary(rows):
        if not rows:return {"n":0}
        actual=np.array([r["actual"] for r in rows]); base=np.array([r["base"] for r in rows]); cand=np.array([r["candidate"] for r in rows])
        b=np.abs(actual-base); c=np.abs(actual-cand);diff=c-b
        groups={}
        for r,d in zip(rows,diff):groups.setdefault((r["season"],r["week"]),[]).append(float(d))
        blocks=[np.array(v) for v in groups.values()];rng=np.random.default_rng(20261224)
        boot=[float(np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]).mean()) for _ in range(2000)]
        return {"n":len(rows),"baseline_mae":float(b.mean()),"candidate_mae":float(c.mean()),"mae_delta":float(diff.mean()),
                "mae_delta_95ci":[float(x) for x in np.quantile(boot,[.025,.975])],
                "baseline_rmse":float(np.sqrt(np.mean((actual-base)**2))),"candidate_rmse":float(np.sqrt(np.mean((actual-cand)**2)))}
    eligible=[r for r in hold if r["x"] is not None]
    outdoor=[r for r in eligible if r["roof"] in ("outdoors","open")]
    report={"generated_at_utc":datetime.now(timezone.utc).isoformat(),"status":"shadow_only","production_modified":False,
            "method":"Frozen 2021–24 ridge fit on weather-only residuals from chronological NFL v2 forecasts; chronological 2025 and season-to-date 2026 holdout. Historical stadium-observed kickoff weather is not a fixed-lead archived forecast. Missing weather and unknown roof use zero adjustment. Total adjustment only, margins and win probabilities unchanged. Rain, snow and gusts displayed as forecast context, not fitted because nflverse schedule lacks matching historical fields.",
            "training_seasons":list(TRAIN),"holdout_seasons":list(HOLDOUT),"fit":fit,"holdout_all":summary(hold),"holdout_weather_known":summary(eligible),"holdout_outdoor_weather_known":summary(outdoor),
            "by_season":{str(s):{"all":summary([r for r in hold if r["season"]==s]),"weather_known":summary([r for r in eligible if r["season"]==s])} for s in HOLDOUT},
            "training_weather_known":len(train),"training_total":sum(r["season"] in TRAIN for r in data)}
    return report

def get_json(url,params=None):
    if params:url+="?"+urllib.parse.urlencode(params)
    req=urllib.request.Request(url,headers={"User-Agent":"SportsModelHub weather research/1.0","Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=20) as r:return json.load(r)

def forecast_site(site,game_start):
    # Hourly UTC; nearest kickoff hour, and following three hours for context.
    params={"latitude":site["lat"],"longitude":site["lon"],"hourly":"temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation_probability,rain,snowfall",
            "temperature_unit":"fahrenheit","wind_speed_unit":"mph","timezone":"GMT","forecast_days":7}
    payload=get_json("https://api.open-meteo.com/v1/forecast",params)
    hr=payload["hourly"]; dt=datetime.fromisoformat(game_start.replace("Z","+00:00"))
    times=[datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in hr["time"]]
    if not times or dt<times[0] or dt>times[-1]:return None
    i=min(range(len(times)),key=lambda j:abs((times[j]-dt).total_seconds()))
    def val(name):
        v=hr.get(name,[]);return number(v[i]) if i<len(v) else None
    def window(name,fn):
        v=[number(x) for x in hr.get(name,[])[i:i+4]]
        return fn(v) if len(v)==4 and all(x is not None for x in v) else None
    return {"forecast_hour_utc":times[i].isoformat(),"temp_f":val("temperature_2m"),"wind_mph":val("wind_speed_10m"),"gust_mph":window("wind_gusts_10m",max),
            "precipitation_probability_pct":window("precipitation_probability",max),"rain_mm_4h":window("rain",sum),"snow_cm_4h":window("snowfall",sum),
            "source":"Open-Meteo hourly grid forecast (10m wind; not in-stadium measurement)"}

def current(df,report,production,locations,forecast=forecast_site):
    now=datetime.now(timezone.utc); schedule={str(r.game_id):r for _,r in df.iterrows()}
    games=[]
    for p in production.get("games",[]):
        dt=str(p.get("game_date_utc"));start=datetime.fromisoformat(dt.replace("Z","+00:00"))
        if start<=now:continue
        r=schedule.get(str(p.get("game_id")))
        if r is None:continue
        try:
            schedule_start=datetime.fromisoformat(f"{r.gameday}T{r.gametime}").replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
        except (TypeError,ValueError):continue
        if schedule_start != start:continue
        # Exact ID, venue name and kickoff from schedule; unknown/retractable roof remains unknown.
        roof=str(r.get("roof")).strip().lower(); site=locations.get(str(r.get("stadium_id")))
        weather=None; status="roof_unknown"
        if roof in ("closed","dome"):status="indoor"
        elif roof in ("outdoors","open"):
            name_matches=site and site.get("name")==str(r.get("stadium"))
            try:
                weather=forecast(site,dt) if name_matches else None
            except Exception as e:
                print("Weather unavailable",p.get("game_id"),str(e)[:160])
            status="forecast" if weather and features(roof,weather.get("wind_mph"),weather.get("temp_f")) is not None else "forecast_unavailable"
        x=features(roof,weather.get("wind_mph") if weather else None,weather.get("temp_f") if weather else None)
        delta=correction(x,report["fit"])
        games.append({"game_id":p["game_id"],"game_date_utc":dt,"away_team":p["away_team"],"home_team":p["home_team"],"stadium":str(r.get("stadium")),
                      "roof":roof if roof in ("closed","dome","outdoors","open") else "unknown","weather_status":status,"weather":weather,"baseline_total":p["predicted_total"],
                      "shadow_total":round(p["predicted_total"]+delta,1),"shadow_adjustment":round(delta,2)})
    return {"generated_at_utc":now.isoformat(),"source_forecast_generated_at_utc":production.get("generated_at_utc"),"week":production.get("week"),"status":"shadow_only",
            "production_modified":False,"source":"nflverse schedule + Open-Meteo forecasts; weather-only candidate", "validation":{k:report[k] for k in ("holdout_all","holdout_weather_known","holdout_outdoor_weather_known","by_season")},
            "games":games}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--backtest",action="store_true");ap.add_argument("--games",default=GAMES);args=ap.parse_args()
    df=pd.read_csv(args.games,low_memory=False).sort_values(["season","week","gameday","gametime"])
    if args.backtest:
        report=validation(df);REPORT.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");print(json.dumps({k:report[k] for k in ("holdout_all","holdout_weather_known","holdout_outdoor_weather_known","by_season")},indent=2),flush=True)
    else:report=json.loads(REPORT.read_text())
    p=json.loads((ROOT/"docs/nfl-latest.json").read_text())
    result=current(df,report,p,json.loads(STADIUMS.read_text()))
    LATEST.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Weather shadow",result["week"],len(result["games"]),sum(g["weather_status"]=="forecast" for g in result["games"]),flush=True)
if __name__=="__main__":main()
