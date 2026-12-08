"""
tests/test_match_engine.py
Checks the fairness, leakage and bookkeeping guarantees of the match engine.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.captain_records import load_captain_records, load_captain_table
from src.data_loader import load_data
from src.match_engine import (
    BOWLING_PLAN, MatchState, captain_logit, iter_history, load_engine,
    predict_match, reconstruct_xi,
)

XI_A = ["V Kohli", "F du Plessis", "GJ Maxwell", "KD Karthik", "RM Patidar", "MK Lomror",
        "Mohammed Siraj", "Yash Dayal", "LH Ferguson", "KV Sharma", "C Green"]
XI_B = ["RG Sharma", "Ishan Kishan", "SA Yadav", "Tilak Varma", "HH Pandya", "TH David",
        "JJ Bumrah", "PP Chawla", "G Coetzee", "N Thushara", "Mohammad Nabi"]
RCB, MI, VENUE = "Royal Challengers Bengaluru", "Mumbai Indians", "Wankhede Stadium"


class EngineTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_engine()
        if cls.bundle is None:
            raise unittest.SkipTest("Run scripts/train_engine.py first")
        cls.state = cls.bundle["state"]

    def predict(self, team1, team2, xi1, xi2, toss_winner, decision, cap1=None, cap2=None):
        return predict_match(self.bundle, self.state, team1, team2, xi1, xi2, VENUE, toss_winner, decision, cap1, cap2)


class TestPredictionFairness(EngineTestCase):
    def test_swapping_teams_gives_the_complement(self):
        a = self.predict(RCB, MI, XI_A, XI_B, RCB, "field")["team1_prob"]
        b = self.predict(MI, RCB, XI_B, XI_A, RCB, "field")["team1_prob"]
        self.assertAlmostEqual(a + b, 1.0, places=9)

    def test_winning_the_toss_moves_probability_towards_the_winner(self):
        won = self.predict(RCB, MI, XI_A, XI_B, RCB, "field")
        lost = self.predict(RCB, MI, XI_A, XI_B, MI, "field")
        self.assertNotEqual(won["team1_prob"], lost["team1_prob"])
        self.assertGreater(won["contributions"]["Toss won"], 0)
        self.assertLess(lost["contributions"]["Toss won"], 0)

    def test_decision_against_venue_trend_helps_the_toss_loser(self):
        # A team that wins the toss and bats where chasing is favoured hands the edge over.
        self.assertGreater(self.state.chase_rate(VENUE), 0.5)
        result = self.predict(RCB, MI, XI_A, XI_B, RCB, "bat")
        self.assertLess(result["contributions"]["Toss decision vs venue"], 0)

    def test_points_add_up_to_the_final_probability(self):
        result = self.predict(RCB, MI, XI_A, XI_B, MI, "bat")
        self.assertAlmostEqual(50 + sum(result["points"].values()), result["team1_prob"] * 100, places=6)

    def test_every_factor_can_affect_the_result(self):
        for name, weight in self.bundle["weights"].items():
            self.assertGreater(weight, 0, name)

    def test_better_xi_is_favoured(self):
        weak = [p for p in self.state.bat if self.state.bat[p]["balls"] < 10][:11]
        result = self.predict(RCB, MI, XI_A, weak, RCB, "field")
        self.assertGreater(result["team1_prob"], 0.5)


class TestProjections(EngineTestCase):
    def test_bowling_plan_covers_twenty_overs(self):
        self.assertEqual(sum(BOWLING_PLAN), 120)
        innings = self.state.project_innings(XI_A, XI_B, VENUE)
        self.assertEqual(sum(b["balls"] for b in innings["bowlers"]), 120)

    def test_projected_figures_are_realistic(self):
        innings = self.state.project_innings(XI_A, XI_B, VENUE)
        self.assertTrue(3 <= innings["wickets"] <= 10, innings["wickets"])
        self.assertTrue(25 <= innings["dots"] <= 65, innings["dots"])
        self.assertTrue(130 <= innings["runs"] <= 230, innings["runs"])

    def test_debutants_fall_back_to_league_rates(self):
        innings = self.state.project_innings(["Debut A", "Debut B"], ["Debut C", "Debut D"], "New Ground")
        self.assertTrue(all(b["exp_econ"] > 0 for b in innings["bowlers"]))


class TestNoLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matches, cls.deliveries = load_data(BASE_DIR)

    def test_later_matches_cannot_change_an_earlier_row(self):
        history = list(iter_history(self.matches, self.deliveries))[:40]
        state = MatchState()
        for rec, grp, _, _ in history[:30]:
            state.update(rec, grp)
        rec, _, xi1, xi2 = history[30]
        args = (rec["team1"], rec["team2"], xi1, xi2, rec["venue"], rec["toss_winner"], rec["toss_decision"])
        before = state.features(*args)
        replay = MatchState()
        for r, g, _, _ in history[:30]:
            replay.update(r, g)
        self.assertEqual(before, replay.features(*args))
        replay.update(history[30][0], history[30][1])
        self.assertNotEqual(before, replay.features(*args))

    def test_reconstruction_fills_short_lineups_only(self):
        observed = [f"P{i}" for i in range(8)]
        neighbours = [f"P{i}" for i in range(5, 14)]
        self.assertEqual(len(reconstruct_xi(observed, neighbours, neighbours)), 11)
        full = [f"P{i}" for i in range(12)]
        self.assertEqual(reconstruct_xi(full, neighbours, neighbours), full)

    def test_lineup_size_no_longer_reveals_the_result(self):
        sizes = [len(x1) for _, _, x1, _ in iter_history(self.matches, self.deliveries)]
        self.assertGreater(sum(s >= 11 for s in sizes) / len(sizes), 0.98)


class TestCaptains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = load_captain_table()
        cls.records = load_captain_records()

    def test_table_covers_every_captain_and_title(self):
        self.assertEqual(len(self.table), 75)
        self.assertEqual(sum(c["titles"] for c in self.table), 19)
        self.assertEqual(self.table[0]["name"], "MS Dhoni")

    def test_each_record_adds_up(self):
        for c in self.table:
            self.assertEqual(c["wins"] + c["losses"] + c["ties"] + c["no_result"], c["played"], c["name"])

    def test_records_are_keyed_by_squad_names(self):
        deliveries = pd.read_csv(BASE_DIR / "data" / "deliveries.csv", usecols=["batter", "bowler"])
        known = set(deliveries["batter"]) | set(deliveries["bowler"])
        self.assertEqual(set(self.records) - known, set())
        self.assertEqual(self.records["RM Patidar"]["wins"], 20)

    def test_uncapped_captain_has_no_record(self):
        self.assertIsNone(self.records.get("V Sooryavanshi"))

    def test_captain_edge_is_capped_and_symmetric(self):
        strong = {"played": 200, "wins": 190}
        weak = {"played": 200, "wins": 10}
        self.assertEqual(captain_logit(strong, weak), 0.10)
        self.assertEqual(captain_logit(weak, strong), -0.10)
        self.assertEqual(captain_logit(None, None), 0.0)


if __name__ == "__main__":
    unittest.main()
