import unittest
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np
from scripts.generate_nfl_weather_shadow import features,correction,current

class TestNFLWeather(unittest.TestCase):
    def test_roof_missing_and_wind_units(self):
        np.testing.assert_array_equal(features("closed",99,-20),[1,0,0,0])
        np.testing.assert_array_equal(features("outdoors",25,20),[0,1.5,1,0])
        self.assertIsNone(features("unknown",25,20))
        self.assertIsNone(features("outdoors",None,20))
        self.assertIsNone(features("open",91,20))
    def test_bounded_total_adjustment(self):
        f={"center":[0,0,0,0],"coefficients":[1,-20,-3,-3]}
        self.assertEqual(correction(None,f),0)
        self.assertEqual(correction(features("outdoors",30,30),f),-6)
    def test_exact_join_and_indoor(self):
        dt=(datetime.now(timezone.utc)+timedelta(hours=24)).replace(second=0,microsecond=0)
        eastern=dt.astimezone(ZoneInfo("America/New_York"))
        row={"game_id":"g","gameday":eastern.strftime('%Y-%m-%d'),"gametime":eastern.strftime('%H:%M'),"roof":"dome","stadium":"Test","stadium_id":"TEST"}
        report={"fit":{"center":[0,0,0,0],"coefficients":[1,-1,-1,-1]},**{k:{} for k in ("holdout_all","holdout_weather_known","holdout_outdoor_weather_known","by_season")}}
        p={"games":[{"game_id":"g","game_date_utc":dt.isoformat(),"away_team":"Away","home_team":"Home","predicted_total":45}]}
        def no_fetch(*a):raise AssertionError("indoor should not call forecast provider")
        result=current(pd.DataFrame([row]),report,p,{},forecast=no_fetch)
        self.assertFalse(result["production_modified"])
        self.assertEqual(result["games"][0]["shadow_total"],46)
        self.assertEqual(result["games"][0]["weather_status"],"indoor")
        row["gametime"]="00:00" if row["gametime"]!="00:00" else "01:00"
        self.assertEqual(current(pd.DataFrame([row]),report,p,{},forecast=no_fetch)["games"],[])
if __name__=="__main__":unittest.main()
