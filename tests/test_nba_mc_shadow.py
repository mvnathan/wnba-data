"""Regression tests for shadow validation; run: python -m unittest discover -s tests -p test_nba_mc_shadow.py."""
import unittest
from datetime import timedelta
import numpy as np

from scripts.nba_mc_shadow import dt, forecast, outputs, prepared, settled_pool


class NBAShadowTests(unittest.TestCase):
    def test_no_same_day_not_settled_or_future_residual(self):
        def row(i, tip, day, issued):
            return ({"game_id": str(i)}, dt(tip), day, dt(issued), np.array([0,220]), np.array([i,220+i]), .5)
        earlier = row(1, "2026-10-26T23:00Z", "2026-10-26", "2026-10-26T16:00Z")
        not_ready = row(2, "2026-10-27T23:00Z", "2026-10-27", "2026-10-27T16:00Z")
        current = row(3, "2026-10-28T23:00Z", "2026-10-28", "2026-10-28T16:00Z")
        future = row(4, "2026-10-30T23:00Z", "2026-10-30", "2026-10-30T16:00Z")
        same_day = row(5, "2026-10-28T14:00Z", "2026-10-28", "2026-10-28T10:00Z")
        all_rows = [future, not_ready, earlier, current, same_day]
        np.testing.assert_array_equal(settled_pool(all_rows, current), [[1,1]])
        self.assertEqual(settled_pool(all_rows,current,timedelta(hours=48)).shape,(0,2))

    def test_publish_before_tip_required(self):
        g = {"game_id":"x","game_date_utc":"2026-10-26T23:00Z","prediction_issued_at":"2026-10-26T16:00Z",
             "prediction_commit":"abc", "predicted_margin":1,"predicted_total":200,"home_win_probability":.52,
             "actual_margin":2,"actual_total":202,"actual_home_score":102,"actual_away_score":100}
        archive={"games":[g]}
        cutoff=dt("2026-10-27T12:00Z")
        rows, exclusions=prepared(archive,{"abc":"2026-10-26T23:01Z"},cutoff)
        self.assertFalse(rows)
        self.assertEqual(exclusions,{"not committed before tip":1})
        rows,_=prepared(archive,{"abc":"2026-10-26T17:00Z"},cutoff)
        self.assertEqual(rows[0][3],dt("2026-10-26T17:00Z"))

    def test_paired_residuals_and_seed(self):
        model=np.array([0,220])
        pool=np.array([[-7,1],[0,4],[2,-1],[9,6]])
        exact,mc=forecast(model,pool,np.random.default_rng(123))
        _,other=forecast(model,pool,np.random.default_rng(123))
        np.testing.assert_array_equal(mc,other)
        self.assertTrue(set(map(tuple,mc)).issubset(set(map(tuple,exact))))
        p,_=outputs(exact)
        self.assertEqual(p, .625)
        self.assertLess(abs(outputs(mc)[0]-p),.02)


if __name__=="__main__":
    unittest.main()
