"""
tests/test_data_quality.py
Checks the cleaned data and the venue phase figures shown in the app.
"""
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import load_data
from src.data_validation import validate_data
from src.match_engine import MatchState, iter_history
from src.venue_features import venue_phase_summary


class TestDataQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matches, cls.deliveries = load_data(BASE_DIR)

    def test_all_integrity_checks_pass(self):
        failed = [r for r in validate_data(self.matches, self.deliveries) if not r["passed"]]
        self.assertEqual(failed, [])

    def test_renamed_grounds_are_merged(self):
        venues = set(self.matches["venue"])
        self.assertNotIn("Subrata Roy Sahara Stadium", venues)
        self.assertNotIn("Sheikh Zayed Stadium", venues)

    def test_different_franchises_stay_separate(self):
        teams = set(self.matches["team1"])
        self.assertIn("Deccan Chargers", teams)
        self.assertIn("Sunrisers Hyderabad", teams)
        self.assertIn("Pune Warriors", teams)
        self.assertIn("Rising Pune Supergiant", teams)

    def test_powerplay_is_per_innings_not_per_match(self):
        summary = venue_phase_summary(self.matches, self.deliveries, "M Chinnaswamy Stadium")
        self.assertAlmostEqual(summary["phases"]["powerplay"]["avg_runs"], 47.4, delta=1.0)

    def test_phase_figures_are_realistic_at_every_venue(self):
        for venue in self.matches["venue"].unique():
            phases = venue_phase_summary(self.matches, self.deliveries, venue)["phases"]
            self.assertTrue(25 <= phases["powerplay"]["avg_runs"] <= 75, venue)
            self.assertTrue(40 <= phases["middle"]["avg_runs"] <= 105, venue)
            self.assertTrue(15 <= phases["death"]["avg_runs"] <= 75, venue)
            self.assertTrue(4 <= phases["powerplay"]["run_rate"] <= 12, venue)

    def test_phases_cover_overs_1_to_20(self):
        balls = self.deliveries
        counted = sum(balls["over"].between(a, b).sum() for a, b in [(0, 5), (6, 14), (15, 19)])
        self.assertEqual(counted, len(balls))

    def test_rain_matches_do_not_affect_score_extremes(self):
        for venue in self.matches["venue"].unique():
            summary = venue_phase_summary(self.matches, self.deliveries, venue)
            if summary["full_length_matches"]:
                self.assertGreaterEqual(summary["lowest_first_innings"], 49, venue)

    def test_retired_hurt_is_not_a_dismissal(self):
        state = MatchState()
        history = iter_history(self.matches, self.deliveries)
        for rec, grp, _, _ in history:
            state.update(rec, grp)
        counted = sum(rec["outs"] for rec in state.bat.values())
        expected = int(((self.deliveries["is_wicket"] == 1)
                        & self.deliveries["match_id"].isin(self.matches["id"])
                        & (self.deliveries["dismissal_kind"] != "retired hurt")).sum())
        self.assertEqual(counted, expected)

    def test_part_time_bowlers_bowl_last(self):
        state = MatchState()
        for rec, grp, _, _ in iter_history(self.matches, self.deliveries):
            state.update(rec, grp)
        xi = ["V Kohli", "JR Hazlewood", "B Kumar", "KH Pandya", "Swapnil Singh", "LS Livingstone",
              "RM Patidar", "PD Salt", "JM Sharma", "TH David", "Suyash Sharma"]
        attack = [player for player, _ in state.bowling_attack(xi)]
        self.assertNotIn("V Kohli", attack[:5])
        self.assertIn("JR Hazlewood", attack[:4])


if __name__ == "__main__":
    unittest.main()
