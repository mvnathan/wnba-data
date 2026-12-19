from copy import deepcopy
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.nfl_espn_benchmark import find_scheduled_benchmark
from scripts import generate_nfl_v2 as generator

DAY = "2026-12-19"
TIP = "2026-12-20T01:20Z"
NOW = datetime.fromisoformat("2026-12-19T22:10:00+00:00")

def fixture():
    def sides(x, y):
        return {"close": {"odds": x}}, {"close": {"odds": y}}
    def pair(x, y, p, q):
        return {"close": {"line": x,"odds": p}}, {"close": {"line": y,"odds": q}}
    mh, ma = sides("-150","+130")
    sh, sa = pair("-2.5","+2.5","-108","-112")
    over, under = pair("o44.5","u44.5","-106","-114")
    dk={"provider":{"id":"100","name":"DraftKings"},
        "moneyline":{"home":mh,"away":ma},
        "pointSpread":{"home":sh,"away":sa},
        "total":{"over":over,"under":under}}
    competition={"date":TIP,"competitors":[
        {"homeAway":"home","team":{"displayName":"Buffalo Bills"}},
        {"homeAway":"away","team":{"displayName":"Chicago Bears"}}],
        "odds":[{"provider":{"id":"101","name":"Another Book"}},dk]}
    event={"id":"test-event","date":TIP,
           "status":{"type":{"name":"STATUS_SCHEDULED","state":"pre","completed":False}},
           "competitions":[competition]}
    return {"events":[event]}

def read(payload=None, now=NOW, **kwargs):
    return find_scheduled_benchmark(payload or fixture(), now, kwargs.get("day",DAY),
        kwargs.get("home","Buffalo Bills"), kwargs.get("away","Chicago Bears"), kwargs.get("tip",TIP))

class BenchmarkTests(TestCase):
    def test_explicit_provider_same_chicago_day_across_utc_midnight(self):
        r=read()
        self.assertEqual(r["local_date"],DAY)
        self.assertEqual(r["source_event_id"],"test-event")
        self.assertEqual(r["markets"]["spread"]["away"],{"line":2.5,"price":-112})
        self.assertEqual(r["markets"]["total"]["under"],{"line":44.5,"price":-114})
        self.assertEqual(r["markets"]["moneyline"]["home"],{"price":-150})
        self.assertEqual(r["timestamp_kind"],"feed_retrieval")
        self.assertFalse(r["book_quote_time_verified"])
        self.assertFalse(r["closing_line_verified"])
        self.assertTrue(r["benchmark_only"])

    def test_wrong_game_wrong_date_and_poststart_are_rejected(self):
        self.assertIsNone(read(home="Chicago Bears",away="Buffalo Bills"))
        self.assertIsNone(read(day="2026-12-20"))
        self.assertIsNone(read(tip="2026-12-20T01:21Z"))
        self.assertIsNone(read(now=datetime.fromisoformat(TIP)))
        x=fixture()
        x["events"][0]["status"]["type"]["state"]="in"
        self.assertIsNone(read(x))

    def test_do_not_take_unrecognized_book_or_duplicate_event(self):
        x=fixture()
        x["events"][0]["competitions"][0]["odds"][1]["provider"]={"id":"100","name":"Unknown"}
        self.assertIsNone(read(x))
        x=fixture()
        x["events"].append(deepcopy(x["events"][0]))
        self.assertIsNone(read(x))

    def test_no_missing_guessed_or_mismatched_prices(self):
        x=fixture()
        odds=x["events"][0]["competitions"][0]["odds"][1]
        odds["pointSpread"]["away"]["close"]["line"]="+3"
        odds["total"]["under"]["close"]["odds"]="NaN"
        odds["moneyline"]["home"]["close"]["odds"]="-70"
        self.assertIsNone(read(x))

    def test_malformed_nested_payloads_fail_closed(self):
        for bad in [17, {"events":23}, {"events":[20,False]}, {"events":[{"id":"x","status":1}]}]:
            self.assertIsNone(read(bad))
        for k in ("competitors","odds"):
            x=fixture()
            x["events"][0]["competitions"][0][k]=17
            self.assertIsNone(read(x))
        x=fixture()
        x["events"][0]["competitions"]=23
        self.assertIsNone(read(x))
    
    @patch.object(generator, "predict_hybrid_context_row")
    @patch.object(generator, "fetch_nfl_scoreboard")
    @patch.object(generator, "fetch_sbr_draftkings")
    @patch.object(generator, "_load")
    @patch.object(generator, "datetime")
    def test_generator_adds_no_edges_or_forecast_changes(self, clock, load, sbr, get, predict):
        clock.now.side_effect=lambda tz:NOW.astimezone(tz)
        clock.fromisoformat.side_effect=datetime.fromisoformat
        load.return_value=pd.DataFrame([{"game_id":"future", "season":2026, "week":15,"game_type":"REG",
            "home_team":"BUF","away_team":"CHI","home_score":None,"away_score":None,"gameday":DAY,"gametime":"20:20"}])
        sbr.return_value=[]
        get.return_value=(fixture(),NOW)
        predict.return_value=({"home_points":24.0,"away_points":20.0,"margin":4.0,"total":44.0,
                               "home_win_probability":.60},"test",{})
        baseline=generator.build()
        row=baseline["games"][0]
        self.assertEqual(baseline["market_event_count"],0)
        self.assertEqual(baseline["market_benchmark_fallback_count"],1)
        self.assertIn("market_benchmark_fallback",row)
        self.assertIsNone(row["market_updated_at"])
        self.assertIsNone(row["model_market_spread_edge"])
        self.assertIsNone(row["model_market_total_edge"])
        self.assertEqual((row["predicted_total"],row["predicted_margin"],row["home_win_probability"]),(44.0,4.0,.60))
        get.assert_called_once_with(DAY)

        get.reset_mock()
        sbr.return_value=[{"home_team":"Buffalo Bills","away_team":"Chicago Bears","commence_time":TIP,
                           "bookmakers":[{"title":"Mockbook","markets":[]}]}]
        generator.build()
        get.assert_not_called()
