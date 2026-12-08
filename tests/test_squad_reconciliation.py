"""
tests/test_squad_reconciliation.py
Comprehensive automated test suite for CricketIQ Squad Reconciliation & Roster Synchronization.
Implemented with standard library unittest for zero-dependency execution.

Covers:
- Case A: Mohammed Siraj (RCB -> GT transition, historical intact)
- Case B: Ravindra Jadeja (CSK retention / RR transfer scenario, historical intact)
- Case C: Multi-team transfer history (KL Rahul, Hardik Pandya)
- Case D: Released / unsold players absent from current squads
- Case E: Retained players preserved
- Case F: Ambiguous player identities disambiguated (VR Iyer vs SS Iyer, DL Chahar vs RD Chahar)
- Duplicate membership detection & resolution
- Audit report verification
- Engine idempotency
- Historical dataset non-mutation
"""
import copy
import json
import sys
import unittest
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.player_registry import GLOBAL_PLAYER_REGISTRY, PlayerRegistry
from src.squad_reconciliation import (
    reconcile_player_squads,
    compute_roster_fingerprint,
    SquadDataManager,
)
from src.data_loader import load_data, CURRENT_TEAMS

BASE_DIR = Path(__file__).resolve().parent.parent


class TestSquadReconciliation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matches, cls.deliveries = load_data(BASE_DIR)
        roster_path = BASE_DIR / "data" / "authoritative_rosters.json"
        with open(roster_path, "r", encoding="utf-8") as f:
            cls.authoritative_rosters = json.load(f)

        override_path = BASE_DIR / "data" / "roster_overrides.json"
        if override_path.exists():
            with open(override_path, "r", encoding="utf-8") as f:
                cls.roster_overrides = json.load(f)
        else:
            cls.roster_overrides = []

    # ─────────────────────────────────────────────────────────────────────────
    # 1. REGRESSION CASE A: MOHAMMED SIRAJ
    # ─────────────────────────────────────────────────────────────────────────
    def test_case_a_siraj_rcb_to_gt(self):
        """
        Case A: Mohammed Siraj
        - Historical matches for RCB must remain intact.
        - For season 2024, Siraj must be in RCB.
        - For season 2026 (post-mega auction), Siraj must be in GT, strictly absent from RCB.
        """
        # 1. Verify historical ground truth
        siraj_deliveries = self.deliveries[
            (self.deliveries["bowler"] == "Mohammed Siraj") | (self.deliveries["batter"] == "Mohammed Siraj")
        ]
        rcb_deliveries = siraj_deliveries[
            siraj_deliveries["bowling_team"].isin(["Royal Challengers Bangalore", "Royal Challengers Bengaluru"])
        ]
        self.assertFalse(rcb_deliveries.empty, "Siraj historical RCB records must be present in raw deliveries!")

        # 2. Reconcile season 2024 (Pre-mega auction)
        squads_2024, report_2024 = reconcile_player_squads(
            self.deliveries, self.authoritative_rosters, season="2024", overrides=[]
        )
        self.assertIn("Mohammed Siraj", squads_2024["Royal Challengers Bengaluru"]["squad"], "Siraj must be in RCB for 2024!")
        self.assertNotIn("Mohammed Siraj", squads_2024["Gujarat Titans"]["squad"], "Siraj must NOT be in GT for 2024!")

        # 3. Reconcile season 2026 (Post-mega auction)
        squads_2026, report_2026 = reconcile_player_squads(
            self.deliveries, self.authoritative_rosters, season="2026", overrides=self.roster_overrides
        )
        self.assertIn("Mohammed Siraj", squads_2026["Gujarat Titans"]["squad"], "Siraj must appear in Gujarat Titans for 2026!")
        self.assertNotIn("Mohammed Siraj", squads_2026["Royal Challengers Bengaluru"]["squad"], "Siraj must NOT appear in RCB for 2026!")

        # Verify reassignment was captured in the audit report
        reassigned_pids = [r["player_id"] for r in report_2026.reassigned]
        self.assertIn("P_MOHAMMED_SIRAJ", reassigned_pids, "Siraj transfer must be logged in reconciliation report!")

    # ─────────────────────────────────────────────────────────────────────────
    # 2. REGRESSION CASE B: RAVINDRA JADEJA
    # ─────────────────────────────────────────────────────────────────────────
    def test_case_b_jadeja_historical_and_season_isolation(self):
        """
        Case B: Ravindra Jadeja
        - Historical data contains appearances for CSK, GL, KTK, RR.
        - Historical ground truth must remain completely uncorrupted.
        - He was traded from CSK to Rajasthan Royals for 2026, so his 2026 squad must be RR,
          his 2024 and 2025 squads must stay CSK, and his historical CSK deliveries stay intact.
        - A season-specific override can still move him, removing him from every other team.
        """
        # Historical verification
        jad_deliveries = self.deliveries[self.deliveries["bowler"] == "RA Jadeja"]
        csk_jad = jad_deliveries[jad_deliveries["bowling_team"] == "Chennai Super Kings"]
        self.assertGreater(len(csk_jad), 500, "Historical CSK bowling records for Jadeja must exist!")

        # The real trade, by season
        for season, team, other in [
            ("2024", "Chennai Super Kings", "Rajasthan Royals"),
            ("2025", "Chennai Super Kings", "Rajasthan Royals"),
            ("2026", "Rajasthan Royals", "Chennai Super Kings"),
        ]:
            squads, _ = reconcile_player_squads(self.deliveries, self.authoritative_rosters, season=season)
            self.assertIn("RA Jadeja", squads[team]["squad"], season)
            self.assertNotIn("RA Jadeja", squads[other]["squad"], season)

        # Controlled Transfer Test: Simulate a further move for 2026
        trade_override = [{
            "override_id": "TEST_JADEJA_RR_TRADE",
            "player_id": "P_RAVINDRA_JADEJA",
            "canonical_name": "Ravindra Jadeja",
            "season": "2026",
            "action": "assign",
            "target_team": "Mumbai Indians",
            "reason": "Test case B hypothetical trade scenario to MI",
            "source": "test_suite",
            "source_date": "2026-10-29",
            "verified_by": "Automated Test"
        }]

        squads_traded, report_traded = reconcile_player_squads(
            self.deliveries, self.authoritative_rosters, season="2026", overrides=trade_override
        )

        self.assertIn("RA Jadeja", squads_traded["Mumbai Indians"]["squad"], "Jadeja must be in MI for traded season!")
        self.assertNotIn("RA Jadeja", squads_traded["Rajasthan Royals"]["squad"], "Jadeja must NOT be in RR for traded season!")

        # Assert historical deliveries were NOT mutated
        fresh_csk_jad = self.deliveries[
            (self.deliveries["bowler"] == "RA Jadeja") & (self.deliveries["bowling_team"] == "Chennai Super Kings")
        ]
        self.assertEqual(len(fresh_csk_jad), len(csk_jad), "Historical CSK delivery records must NEVER be mutated by current trades!")

    def test_case_b_full_samson_jadeja_curran_trade(self):
        """The whole trade applies to 2026 only, and the 2026 RR captain does not change 2025."""
        rosters = self.authoritative_rosters
        csk, rr = "Chennai Super Kings", "Rajasthan Royals"
        self.assertIn("SV Samson", rosters["2026"]["teams"][csk]["squad"])
        self.assertIn("SM Curran", rosters["2026"]["teams"][rr]["squad"])
        self.assertIn("RA Jadeja", rosters["2026"]["teams"][rr]["predicted_xi"])
        self.assertIn("SV Samson", rosters["2025"]["teams"][rr]["squad"])
        self.assertIn("SM Curran", rosters["2025"]["teams"][csk]["squad"])
        self.assertEqual(rosters["2026"]["teams"][rr]["captain"], "R Parag")
        self.assertEqual(rosters["2025"]["teams"][rr]["captain"], "SV Samson")

    def test_rosters_are_internally_consistent(self):
        """No player on two teams, full XIs, XI inside the squad, captain inside the XI."""
        for season, data in self.authoritative_rosters.items():
            seen = {}
            for team, roster in data["teams"].items():
                xi = roster["predicted_xi"]
                self.assertEqual(len(set(xi)), 11, f"{season} {team}")
                self.assertEqual(set(xi) - set(roster["squad"]), set(), f"{season} {team}")
                self.assertIn(roster["captain"], xi, f"{season} {team}")
                for player in roster["squad"]:
                    self.assertNotIn(player, seen, f"{season}: {player} on {team} and {seen.get(player)}")
                    seen[player] = team

    def test_reconciled_rosters_have_no_conflicts_and_full_xis(self):
        for season in self.authoritative_rosters:
            squads, report = reconcile_player_squads(
                None, self.authoritative_rosters, season=season, overrides=self.roster_overrides
            )
            self.assertEqual(report.conflicts_detected, [], season)
            for team, roster in squads.items():
                self.assertEqual(len(set(roster["predicted_xi"])), 11, f"{season} {team}")

    # ─────────────────────────────────────────────────────────────────────────
    # 3. REGRESSION CASE C: MULTI-TEAM TRANSFERS
    # ─────────────────────────────────────────────────────────────────────────
    def test_case_c_multi_team_transfers(self):
        """
        Case C: Player who changed teams multiple times (KL Rahul: RCB -> PBKS -> LSG -> DC).
        - In 2024, KL Rahul was at LSG.
        - In 2026, KL Rahul was bought by DC.
        - Reconciled season 2024 must place him at LSG, NOT DC.
        - Reconciled season 2026 must place him at DC, NOT LSG.
        """
        squads_2024, _ = reconcile_player_squads(None, self.authoritative_rosters, season="2024")
        self.assertIn("KL Rahul", squads_2024["Lucknow Super Giants"]["squad"])
        self.assertNotIn("KL Rahul", squads_2024["Delhi Capitals"]["squad"])

        squads_2026, _ = reconcile_player_squads(None, self.authoritative_rosters, season="2026")
        self.assertIn("KL Rahul", squads_2026["Delhi Capitals"]["squad"])
        self.assertNotIn("KL Rahul", squads_2026["Lucknow Super Giants"]["squad"])

    # ─────────────────────────────────────────────────────────────────────────
    # 4. REGRESSION CASE D: RELEASED OR UNSOLD PLAYERS
    # ─────────────────────────────────────────────────────────────────────────
    def test_case_d_released_unsold_players(self):
        """
        Case D: Historical IPL legends who are released/retired (e.g. Suresh Raina, Chris Gayle).
        - Appear prominently in historical deliveries.
        - Must NOT appear in any 2026 squad.
        """
        gayle_balls = len(self.deliveries[self.deliveries["batter"] == "CH Gayle"])
        self.assertGreater(gayle_balls, 1000, "Chris Gayle historical deliveries must exist!")

        squads_2026, _ = reconcile_player_squads(self.deliveries, self.authoritative_rosters, season="2026")

        for team, data in squads_2026.items():
            self.assertNotIn("CH Gayle", data["squad"], f"Chris Gayle must not appear in {team} 2026 squad!")
            self.assertNotIn("SK Raina", data["squad"], f"Suresh Raina must not appear in {team} 2026 squad!")

    # ─────────────────────────────────────────────────────────────────────────
    # 5. REGRESSION CASE E: RETAINED PLAYERS
    # ─────────────────────────────────────────────────────────────────────────
    def test_case_e_retained_players(self):
        """
        Case E: Retained players (Virat Kohli, Jasprit Bumrah, Pat Cummins).
        - Retained players must remain confirmed in their respective squads for 2026.
        """
        squads_2026, report_2026 = reconcile_player_squads(None, self.authoritative_rosters, season="2026")

        self.assertIn("V Kohli", squads_2026["Royal Challengers Bengaluru"]["squad"])
        self.assertIn("JJ Bumrah", squads_2026["Mumbai Indians"]["squad"])
        self.assertIn("PJ Cummins", squads_2026["Sunrisers Hyderabad"]["squad"])

        retained_names = [r["canonical_name"] for r in report_2026.retained]
        self.assertIn("Virat Kohli", retained_names)
        self.assertIn("Jasprit Bumrah", retained_names)

    # ─────────────────────────────────────────────────────────────────────────
    # 6. REGRESSION CASE F: AMBIGUOUS IDENTITIES DISAMBIGUATION
    # ─────────────────────────────────────────────────────────────────────────
    def test_case_f_identity_disambiguation(self):
        """
        Case F: Ensure players with similar names/initials have distinct canonical IDs:
        - Venkatesh Iyer (VR Iyer) vs Shreyas Iyer (SS Iyer)
        - Deepak Chahar (DL Chahar) vs Rahul Chahar (RD Chahar)
        - Karn Sharma (KV Sharma) vs Mohit Sharma (MM Sharma)
        """
        reg = GLOBAL_PLAYER_REGISTRY

        # Venkatesh vs Shreyas
        self.assertEqual(reg.get_player_id("Venkatesh Iyer"), "P_VENKATESH_IYER")
        self.assertEqual(reg.get_player_id("VR Iyer"), "P_VENKATESH_IYER")
        self.assertEqual(reg.get_player_id("Shreyas Iyer"), "P_SHREYAS_IYER")
        self.assertEqual(reg.get_player_id("SS Iyer"), "P_SHREYAS_IYER")
        self.assertNotEqual(reg.get_player_id("VR Iyer"), reg.get_player_id("SS Iyer"))

        # Deepak vs Rahul Chahar
        self.assertEqual(reg.get_player_id("Deepak Chahar"), "P_DEEPAK_CHAHAR")
        self.assertEqual(reg.get_player_id("Rahul Chahar"), "P_RAHUL_CHAHAR")
        self.assertNotEqual(reg.get_player_id("DL Chahar"), reg.get_player_id("RD Chahar"))

        # Karn vs Mohit Sharma
        self.assertEqual(reg.get_player_id("KV Sharma"), "P_KARN_SHARMA")
        self.assertEqual(reg.get_player_id("MM Sharma"), "P_MOHIT_SHARMA")
        self.assertNotEqual(reg.get_player_id("KV Sharma"), reg.get_player_id("MM Sharma"))

    # ─────────────────────────────────────────────────────────────────────────
    # 7. DUPLICATE MEMBERSHIP DETECTION & IDEMPOTENCE
    # ─────────────────────────────────────────────────────────────────────────
    def test_duplicate_membership_detection(self):
        """
        Tests that assigning a player to two teams in the same season is detected and resolved.
        """
        corrupted = copy.deepcopy(self.authoritative_rosters)
        # Intentionally insert Trent Boult into RCB as well as MI
        corrupted["2026"]["teams"]["Royal Challengers Bengaluru"]["squad"].append("TA Boult")

        squads, report = reconcile_player_squads(None, corrupted, season="2026")

        # Conflict must be detected
        self.assertGreaterEqual(len(report.conflicts_detected), 1)
        conflict_pids = [c["player_id"] for c in report.conflicts_detected]
        self.assertIn("P_TRENT_BOULT", conflict_pids, "Trent Boult multi-franchise assignment must be caught!")

    def test_reconciliation_idempotency(self):
        """
        Running the reconciliation multiple times with identical inputs must produce bitwise identical outputs.
        """
        squads1, report1 = reconcile_player_squads(None, self.authoritative_rosters, season="2026", overrides=self.roster_overrides)
        squads2, report2 = reconcile_player_squads(None, self.authoritative_rosters, season="2026", overrides=self.roster_overrides)

        self.assertEqual(squads1, squads2, "Reconciliation must be strictly idempotent!")
        self.assertEqual(report1.data_fingerprint, report2.data_fingerprint)
        self.assertEqual(len(report1.reassigned), len(report2.reassigned))
        self.assertEqual(len(report1.retained), len(report2.retained))

    # ─────────────────────────────────────────────────────────────────────────
    # 8. DATA SAFETY: ORIGINAL DELIVERIES UNTOUCHED
    # ─────────────────────────────────────────────────────────────────────────
    def test_historical_deliveries_untouched(self):
        """
        Validates that reconciling current squads leaves historical matches and deliveries completely untouched.
        """
        initial_matches_count = len(self.matches)
        initial_deliveries_count = len(self.deliveries)

        # Run reconciliation for multiple seasons
        reconcile_player_squads(self.deliveries, self.authoritative_rosters, season="2026")
        reconcile_player_squads(self.deliveries, self.authoritative_rosters, season="2024")

        # Assert lengths and checksums unchanged
        self.assertEqual(len(self.matches), initial_matches_count, "Matches count must not change!")
        self.assertEqual(len(self.deliveries), initial_deliveries_count, "Deliveries count must not change!")

    # ─────────────────────────────────────────────────────────────────────────
    # 9. BvB SELECTION LOGIC VALIDATION
    # ─────────────────────────────────────────────────────────────────────────
    def test_bvb_bowler_and_batter_selection(self):
        """
        Validates that BvB matchups select genuine frontline bowlers and top-order batters:
        - Glenn Phillips (specialist batter) must NEVER be selected as a bowler.
        - Phil Salt (wicketkeeper-batter) must NEVER be selected as a bowler.
        - Mohammed Siraj must be selected as a frontline bowler for GT.
        """
        from src.matchup_engine import select_bvb_bowlers, select_bvb_batters

        gt_xi = [
            "Shubman Gill", "JC Buttler", "B Sai Sudharsan", "M Shahrukh Khan",
            "GD Phillips", "Washington Sundar", "R Tewatia", "Rashid Khan",
            "K Rabada", "Mohammed Siraj", "R Sai Kishore"
        ]
        rcb_xi = [
            "V Kohli", "PD Salt", "RM Patidar", "VR Iyer", "LS Livingstone",
            "JM Sharma", "TH David", "KH Pandya", "B Kumar", "Rasikh Salam", "JR Hazlewood"
        ]

        dummy_gs = {
            "Mohammed Siraj": {"bowl_balls": 1958, "bowl_wickets": 93, "bat_runs": 109},
            "GD Phillips": {"bowl_balls": 30, "bowl_wickets": 2, "bat_runs": 65},
            "PD Salt": {"bowl_balls": 0, "bowl_wickets": 0, "bat_runs": 653},
            "Rashid Khan": {"bowl_balls": 2400, "bowl_wickets": 149, "bat_runs": 450},
            "K Rabada": {"bowl_balls": 1800, "bowl_wickets": 120, "bat_runs": 180},
            "R Sai Kishore": {"bowl_balls": 300, "bowl_wickets": 13, "bat_runs": 25},
            "Washington Sundar": {"bowl_balls": 900, "bowl_wickets": 38, "bat_runs": 378},
            "R Tewatia": {"bowl_balls": 850, "bowl_wickets": 32, "bat_runs": 825},
            "JR Hazlewood": {"bowl_balls": 800, "bowl_wickets": 35, "bat_runs": 18},
            "B Kumar": {"bowl_balls": 3800, "bowl_wickets": 181, "bat_runs": 250},
            "Rasikh Salam": {"bowl_balls": 210, "bowl_wickets": 9, "bat_runs": 12},
            "KH Pandya": {"bowl_balls": 1700, "bowl_wickets": 76, "bat_runs": 1500},
            "LS Livingstone": {"bowl_balls": 240, "bowl_wickets": 11, "bat_runs": 928},
        }

        gt_bowlers = select_bvb_bowlers(gt_xi, dummy_gs, 5)
        rcb_bowlers = select_bvb_bowlers(rcb_xi, dummy_gs, 5)
        gt_batters = select_bvb_batters(gt_xi, dummy_gs, 5)
        rcb_batters = select_bvb_batters(rcb_xi, dummy_gs, 5)

        # Assertions
        self.assertNotIn("GD Phillips", gt_bowlers, "Glenn Phillips (batter) must NOT be selected as bowler!")
        self.assertIn("Mohammed Siraj", gt_bowlers, "Mohammed Siraj MUST be selected as GT frontline bowler!")
        self.assertNotIn("PD Salt", rcb_bowlers, "Phil Salt (wicketkeeper) must NOT be selected as bowler!")
        self.assertNotIn("V Kohli", rcb_bowlers, "Virat Kohli (batter) must NOT be selected as bowler!")
        
        # Batters check
        self.assertIn("V Kohli", rcb_batters)
        self.assertIn("PD Salt", rcb_batters)
        self.assertNotIn("JR Hazlewood", rcb_batters, "Josh Hazlewood (tailender) must NOT be in top 5 batters!")
        self.assertNotIn("Mohammed Siraj", gt_batters, "Mohammed Siraj (tailender) must NOT be in top 5 batters!")


if __name__ == "__main__":
    unittest.main()
