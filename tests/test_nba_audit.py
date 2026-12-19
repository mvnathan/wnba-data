"""Synthetic decision-audit tests. No archive or network dependency."""
from datetime import datetime, timedelta, timezone
import unittest
from scripts.audit_nba_decisions import (
    build_report, decimal, flat_market, market_result, meets_terms, score_pair, select,
)
from src.nba_model import parse_market

T = datetime(2026, 12, 2, 23, tzinfo=timezone.utc)

def quote(minutes, *, book="Mockbook", observed=None, game_id="1", total=221.5):
    commit = T - timedelta(minutes=minutes)
    return {
        "issued": commit-timedelta(seconds=3), "committed": commit, "sha": str(minutes),
        "game": {"game_id":game_id,"date":T.isoformat(),"market_bookmaker":book,
                 "market_updated_at":(observed or commit).isoformat(),
                 "home_win_probability":.65,"market_home_moneyline":-125,
                 "market_away_moneyline":115,"predicted_margin":7,
                 "predicted_total":228,"market_home_spread":-2.5,"market_away_spread":2.5,
                 "market_total":total,"market_under_total":total},
    }

class ShadowAuditTest(unittest.TestCase):
    def test_reject_next_snapshot_and_at_tip(self):
        rows = [quote(180), quote(60), quote(0), quote(-10)]
        self.assertEqual([r["sha"] for r in select(rows,T,T-timedelta(minutes=120),require_pair=True)], ["180"])
        self.assertEqual([r["sha"] for r in select(rows,T,T,require_pair=True)], ["180","60"])

    def test_reject_future_or_stale_capture(self):
        rows = [quote(120,observed=T), quote(300), quote(130)]
        self.assertEqual([r["sha"] for r in select(rows,T,T-timedelta(minutes=120),20,True)], ["130"])

    def test_offsets_benchmarks_and_published_vs_close(self):
        actual = {"game_id":"1","game_date_utc":T.isoformat(),"actual_margin":4,"actual_total":229}
        out=build_report([actual],{"1":[quote(150),quote(40,book="Otherbook")]},
                         "2026-12-02","2026-12-02",-2.5,120,180)
        self.assertEqual(out["fixed_horizon"]["n"],1)
        self.assertEqual(out["last_median_minutes_before_tip"],40)
        self.assertEqual(out["same_book_observed_movement_not_clv"]["n_pairs"],0)
        self.assertEqual(out["fixed_horizon"]["total"]["n_with_exact_juice"],0)
        self.assertEqual(out["fixed_horizon"]["total_shadow_mae"],3.5)
        self.assertIn("not available",out["closing_line_status"])

    def test_exact_points_and_price_no_imputation(self):
        a={"actual_margin":4,"actual_total":221}
        g=quote(180)["game"]
        self.assertEqual(market_result(a,g,"spread",4),("win",None))
        g["market_home_spread_price"]=-125
        self.assertEqual(market_result(a,g,"spread",4),("win",.8))
        self.assertEqual(market_result(a,g,"total",6),("loss",None))
        g["market_over_total_price"]=-107
        self.assertEqual(market_result(a,g,"total",6),("loss",-1.0))
        g["market_total"]=221
        self.assertEqual(market_result(a,g,"total",6),("push",None)) # mismatched sides, no price
        g["market_under_total"]=221
        self.assertEqual(market_result(a,g,"total",6),("push",0.0))

    def test_live_phase_excluded_and_quote_rules(self):
        live=quote(60)
        live["game"]["status"]="In Progress"
        self.assertFalse(select([live],T,T,require_pair=True))
        self.assertTrue(meets_terms("total","over",206.5,206.5,-110,-112))
        self.assertFalse(meets_terms("total","over",207.5,206.5,+100,-112))
        self.assertTrue(meets_terms("spread","away",4,4,-109,-110))
        self.assertFalse(meets_terms("spread","away",4,4,-119,-110))
        self.assertFalse(meets_terms("spread","away",3.5,4,-105,-110))
        self.assertTrue(meets_terms("spread","away",3.5,3.5,-103,-105))

    def test_valid_price_and_complement(self):
        for x in (0, 5, None, float("nan"), float("inf")):
            self.assertIsNone(decimal(x))
        self.assertEqual(decimal(+100),2)
        self.assertEqual(decimal(-200),1.5)
        self.assertEqual(score_pair(.5,1,-110,-110),(.25,.25))

    def test_parse_market_retains_each_offered_side(self):
        payload=[{"home_team":"Home","away_team":"Away","bookmakers":[{
            "title":"Mockbook","last_update":"2026-12-02T20:00:00+00:00",
            "markets":[{"key":"h2h","outcomes":[{"name":"Home","price":-130},{"name":"Away","price":120}]},
                       {"key":"spreads","outcomes":[{"name":"Home","point":-2.5,"price":-106},{"name":"Away","point":2.5,"price":-114}]},
                       {"key":"totals","outcomes":[{"name":"Over","point":221.5,"price":-111},{"name":"Under","point":221.5,"price":-109}]}]
        }]}]
        g=parse_market(payload,"Home","Away")
        legacy= {"market_bookmaker":"Mockbook","market_updated_at":"2026-12-02T20:00:00+00:00",
                 "market_home_moneyline":-130,"market_away_moneyline":120,
                 "market_home_spread":-2.5,"market_away_spread":2.5,"market_total":221.5}
        self.assertEqual({k:g[k] for k in legacy},legacy)
        self.assertEqual((g["market_home_spread_price"],g["market_away_spread_price"]),(-106,-114))
        self.assertEqual((g["market_over_total_price"],g["market_under_total_price"]),(-111,-109))
        self.assertEqual(g["market_observed_at"],g["market_updated_at"])
        self.assertEqual(g["market_observed_at_kind"],"feed_fetch")
        self.assertNotIn("market_bookmaker_quote_at",g)
        self.assertEqual(parse_market(payload,"Different","Away"),{})
        del payload[0]["bookmakers"][0]["last_update"]
        del payload[0]["bookmakers"][0]["markets"][2]["outcomes"][0]["price"]
        incomplete=parse_market(payload,"Home","Away")
        self.assertIsNone(incomplete["market_observed_at"])
        self.assertIsNone(incomplete["market_observed_at_kind"])
        self.assertIsNone(incomplete["market_over_total_price"])

if __name__ == "__main__":
    unittest.main()
