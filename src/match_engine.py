"""
src/match_engine.py
Pre-match prediction engine: player, head-to-head, venue, toss and captain evidence.

The same MatchState code produces the features for historical training rows and for
live predictions, so the model is always scored on inputs it was trained on. History is
replayed in date order and each row only sees matches played before it.
"""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.player_features import NON_BOWLER_DISMISSALS
from src.player_registry import GLOBAL_PLAYER_REGISTRY

BASE_DIR = Path(__file__).resolve().parent.parent
ENGINE_PATH = BASE_DIR / "models" / "cricketiq_engine.pkl"

# Share of a side's balls faced by batting position, and balls bowled by bowling rank.
BATTING_WEIGHTS = [0.22, 0.20, 0.17, 0.14, 0.12, 0.09, 0.06]
BOWLING_PLAN = [24, 24, 24, 24, 18, 6]

H2H_PRIOR_BALLS = 30
VENUE_PRIOR_BALLS = 48
VENUE_FACTOR_PRIOR_BALLS = 600
VENUE_RESULT_PRIOR = 10
TEAM_VENUE_PRIOR = 10
TEAM_FORM_MATCHES = 14
TEAM_FORM_PRIOR = 7
H2H_NET_PRIOR_BALLS = 60
H2H_NET_BENCHMARK = 40.0
DISMISSAL_RUN_COST = 18.0

ROLE_PRIOR_MATCHES = 3
BOWLER_BALLS_BY_ROLE = {"bowl": 18.0, "all": 9.0}
BATTER_BALLS_BY_ROLE = {"bat": 15.0, "wk": 15.0, "all": 12.0, "bowl": 4.0}
HOME_LOOKBACK_MATCHES = 30
HOME_MIN_SHARE = 0.25

CAPTAIN_PRIOR_MATCHES = 20
CAPTAIN_LOGIT_WEIGHT = 0.6
CAPTAIN_LOGIT_CAP = 0.10

FEATURE_GROUPS = {
    "Batting strength": [
        "bat_avg", "bat_sr", "bat_pp_sr", "bat_death_sr", "bat_boundary", "bat_recent_sr",
    ],
    "Bowling strength": [
        "bowl_econ", "bowl_wicket_rate", "bowl_dot_rate", "bowl_pp_econ", "bowl_death_econ",
    ],
    "Batter vs bowler": ["h2h_net"],
    "Expected wickets, dots & runs": ["proj_wickets", "proj_dots", "proj_runs"],
    "Player form at venue": ["venue_bat_form", "venue_bowl_form"],
    "Team record at venue": ["team_venue"],
    "Home ground": ["home_ground"],
    "Recent team form": ["team_form"],
    "Toss won": ["toss_won"],
    "Toss decision vs venue": ["toss_edge"],
}
ALL_RAW_FEATURES = [f for names in FEATURE_GROUPS.values() for f in names]

# Relative importance of each factor. These are set by judgement, not fitted: single-factor
# signal in T20 is too weak (AUC 0.50-0.55) for a fit to rank them, and fitted weights drop
# some factors to zero. Only the overall strength of the scorecard is learned from results.
RELATIVE_WEIGHTS = {
    "Batting strength": 1.0,
    "Bowling strength": 1.0,
    "Batter vs bowler": 0.5,
    "Expected wickets, dots & runs": 0.5,
    "Player form at venue": 0.5,
    "Team record at venue": 0.5,
    "Home ground": 1.0,
    "Recent team form": 1.0,
    "Toss won": 0.25,
    "Toss decision vs venue": 0.25,
}


def _shrink(total: float, n: float, prior: float, weight: float) -> float:
    return (total + prior * weight) / (n + weight)


class MatchState:
    """Running record of everything known about players and venues so far."""

    def __init__(self) -> None:
        self.bat: dict[str, dict] = {}
        self.bowl: dict[str, dict] = {}
        self.h2h: dict[tuple, dict] = {}
        self.venue_bat: dict[tuple, dict] = {}
        self.venue_bowl: dict[tuple, dict] = {}
        self.venue: dict[str, dict] = {}
        self.team_venue: dict[tuple, list] = {}
        self.team_results: dict[str, list] = {}
        self.team_recent_venues: dict[str, list] = {}
        self.played: dict[str, int] = {}
        # Seeded with typical T20 rates so the very first matches stay well-defined.
        self.league = {"balls": 6000, "runs": 7800, "wickets": 300, "dots": 2100}

    # ── Updating ──────────────────────────────────────────────────────────────

    def update(self, match: dict, deliveries: pd.DataFrame) -> None:
        """Add one finished match to the record. Super overs are excluded."""
        venue = match["venue"]
        innings_seen: set[tuple] = set()
        spells: set[tuple] = set()
        vrec = self.venue.setdefault(venue, {
            "balls": 0, "runs": 0, "wickets": 0, "dots": 0,
            "matches": 0, "chase_wins": 0, "chase_n": 0, "first_inn_runs": 0,
        })

        regular = deliveries[deliveries["inning"] <= 2]
        columns = zip(
            regular["inning"].values, regular["over"].values, regular["batter"].values,
            regular["bowler"].values, regular["batsman_runs"].values, regular["extra_runs"].values,
            regular["extras_type"].values, regular["is_wicket"].values,
            regular["player_dismissed"].values, regular["dismissal_kind"].values,
        )
        for inning, over, batter, bowler, bat_runs, extra, ext_type, is_wkt, dismissed, kind in columns:
            bat_runs, extra, is_wkt = int(bat_runs), int(extra), bool(is_wkt)
            is_wide = ext_type == "wides"
            is_no_ball = ext_type == "noballs"
            legal = not (is_wide or is_no_ball)
            conceded = bat_runs + (extra if (is_wide or is_no_ball) else 0)
            bowler_wicket = is_wkt and kind not in NON_BOWLER_DISMISSALS

            b = self.bat.setdefault(batter, _new_bat())
            hh = self.h2h.setdefault((batter, bowler), {"runs": 0, "balls": 0, "outs": 0, "dots": 0, "conceded": 0})
            vb = self.venue_bat.setdefault((venue, batter), {"runs": 0, "balls": 0, "outs": 0, "innings": 0})
            if (inning, batter) not in innings_seen:
                innings_seen.add((inning, batter))
                b["innings"] += 1
                vb["innings"] += 1
                b["recent"].append([0, 0])
                b["recent"][:] = b["recent"][-10:]

            if not is_wide:
                b["balls"] += 1
                b["runs"] += bat_runs
                vb["balls"] += 1
                vb["runs"] += bat_runs
                b["recent"][-1][0] += bat_runs
                b["recent"][-1][1] += 1
                hh["balls"] += 1
                hh["runs"] += bat_runs
                if bat_runs == 0:
                    b["dots"] += 1
                if bat_runs in (4, 6):
                    b["boundaries"] += 1
                if over < 6:
                    b["pp_runs"] += bat_runs
                    b["pp_balls"] += 1
                elif over >= 15:
                    b["death_runs"] += bat_runs
                    b["death_balls"] += 1

            hh["conceded"] += conceded
            if is_wkt and isinstance(dismissed, str) and kind != "retired hurt":
                self.bat.setdefault(dismissed, _new_bat())["outs"] += 1
                self.venue_bat.setdefault(
                    (venue, dismissed), {"runs": 0, "balls": 0, "outs": 0, "innings": 0}
                )["outs"] += 1
                if dismissed == batter and bowler_wicket:
                    hh["outs"] += 1

            w = self.bowl.setdefault(bowler, _new_bowl())
            vw = self.venue_bowl.setdefault(
                (venue, bowler), {"runs": 0, "balls": 0, "wickets": 0, "dots": 0, "matches": 0}
            )
            if (bowler,) not in spells:
                spells.add((bowler,))
                w["matches"] += 1
                vw["matches"] += 1
            w["runs"] += conceded
            vw["runs"] += conceded
            vrec["runs"] += bat_runs + extra
            self.league["runs"] += bat_runs + extra
            if bowler_wicket:
                w["wickets"] += 1
                vw["wickets"] += 1
                vrec["wickets"] += 1
                self.league["wickets"] += 1
            if over < 6:
                w["pp_runs"] += conceded
            elif over >= 15:
                w["death_runs"] += conceded
            if legal:
                dot = conceded == 0
                w["balls"] += 1
                vw["balls"] += 1
                vrec["balls"] += 1
                self.league["balls"] += 1
                if over < 6:
                    w["pp_balls"] += 1
                elif over >= 15:
                    w["death_balls"] += 1
                if dot:
                    w["dots"] += 1
                    vw["dots"] += 1
                    hh["dots"] += 1
                    vrec["dots"] += 1
                    self.league["dots"] += 1

        for player in set(regular["batter"]) | set(regular["non_striker"]) | set(regular["bowler"]):
            self.played[player] = self.played.get(player, 0) + 1

        vrec["matches"] += 1
        vrec["first_inn_runs"] += int(regular.loc[regular["inning"] == 1, "total_runs"].sum())
        second = regular[regular["inning"] == 2]
        if not second.empty:
            vrec["chase_n"] += 1
            vrec["chase_wins"] += int(second["batting_team"].iloc[0] == match["winner"])
        for team in (match["team1"], match["team2"]):
            rec = self.team_venue.setdefault((team, venue), [0, 0])
            rec[0] += int(match["winner"] == team)
            rec[1] += 1
            self.team_results.setdefault(team, []).append(int(match["winner"] == team))
            recent_venues = self.team_recent_venues.setdefault(team, [])
            recent_venues.append(venue)
            recent_venues[:] = recent_venues[-HOME_LOOKBACK_MATCHES:]

    # ── League and venue rates ────────────────────────────────────────────────

    def league_rates(self) -> dict:
        lg = self.league
        return {
            "runs": lg["runs"] / lg["balls"],
            "wickets": lg["wickets"] / lg["balls"],
            "dots": lg["dots"] / lg["balls"],
        }

    def venue_factors(self, venue: str) -> dict:
        """How this ground compares with the league, shrunk towards no difference."""
        lg = self.league_rates()
        rec = self.venue.get(venue)
        if not rec:
            return {"runs": 1.0, "wickets": 1.0, "dots": 1.0}
        return {
            key: _shrink(rec[key], rec["balls"], lg[key], VENUE_FACTOR_PRIOR_BALLS) / lg[key]
            for key in ("runs", "wickets", "dots")
        }

    def chase_rate(self, venue: str) -> float:
        rec = self.venue.get(venue)
        if not rec:
            return 0.5
        return _shrink(rec["chase_wins"], rec["chase_n"], 0.5, VENUE_RESULT_PRIOR)

    # ── Player profiles ───────────────────────────────────────────────────────

    def bat_profile(self, player: str) -> dict:
        b = self.bat.get(player) or _new_bat()
        lg = self.league_rates()
        recent_runs = sum(r for r, _ in b["recent"])
        recent_balls = sum(n for _, n in b["recent"])
        return {
            "innings": b["innings"],
            "runs": b["runs"],
            "balls": b["balls"],
            "outs": b["outs"],
            "avg": _shrink(b["runs"], b["outs"], 22.0, 5),
            "sr": _shrink(b["runs"], b["balls"], 1.25, 30) * 100,
            "pp_sr": _shrink(b["pp_runs"], b["pp_balls"], 1.20, 30) * 100,
            "death_sr": _shrink(b["death_runs"], b["death_balls"], 1.40, 30) * 100,
            "recent_sr": _shrink(recent_runs, recent_balls, 1.25, 30) * 100,
            "boundary_rate": _shrink(b["boundaries"], b["balls"], 0.15, 30),
            "runs_per_ball": _shrink(b["runs"], b["balls"], lg["runs"], 30),
            "out_rate": _shrink(b["outs"], b["balls"], lg["wickets"], 30),
            "dot_rate": _shrink(b["dots"], b["balls"], lg["dots"], 30),
            "balls_per_innings": b["balls"] / max(b["innings"], 1),
        }

    def bowl_profile(self, player: str) -> dict:
        w = self.bowl.get(player) or _new_bowl()
        lg = self.league_rates()
        return {
            "matches": w["matches"],
            "balls": w["balls"],
            "runs": w["runs"],
            "wickets": w["wickets"],
            "dots": w["dots"],
            "econ": _shrink(w["runs"], w["balls"], lg["runs"], 60) * 6,
            "wicket_rate": _shrink(w["wickets"], w["balls"], lg["wickets"], 60),
            "dot_rate": _shrink(w["dots"], w["balls"], lg["dots"], 60),
            "pp_econ": _shrink(w["pp_runs"], w["pp_balls"], 7.5 / 6, 60) * 6,
            "death_econ": _shrink(w["death_runs"], w["death_balls"], 10.0 / 6, 60) * 6,
            "runs_per_ball": _shrink(w["runs"], w["balls"], lg["runs"], 60),
        }

    # ── Line-ups ──────────────────────────────────────────────────────────────

    def batting_order(self, xi: list[str]) -> list[str]:
        """Most balls faced per innings first, so training and live rows sort alike."""
        def workload(player: str) -> float:
            prior = BATTER_BALLS_BY_ROLE.get(_role(player), 15.0)
            rec = self.bat.get(player)
            balls, innings = (rec["balls"], rec["innings"]) if rec else (0, 0)
            return _shrink(balls, innings, prior, ROLE_PRIOR_MATCHES)

        return sorted(xi, key=lambda p: (-workload(p), p))[:len(BATTING_WEIGHTS)]

    def bowling_attack(self, xi: list[str]) -> list[tuple[str, int]]:
        """Most balls bowled per match played first, so part-timers bowl last."""
        def workload(player: str) -> float:
            prior = BOWLER_BALLS_BY_ROLE.get(_role(player), 0.0)
            rec = self.bowl.get(player)
            return _shrink(rec["balls"] if rec else 0, self.played.get(player, 0), prior, ROLE_PRIOR_MATCHES)

        ranked = sorted(xi, key=lambda p: (-workload(p), p))
        return list(zip(ranked, BOWLING_PLAN))

    # ── Projections ───────────────────────────────────────────────────────────

    def project_bowler(self, bowler: str, balls: int, opposition: list[str], venue: str) -> dict:
        """Expected dots, wickets and runs for one bowler against one batting order."""
        prof = self.bowl_profile(bowler)
        lg = self.league_rates()
        wicket = dot = runs = 0.0
        for batter, share in zip(opposition, _normalised(BATTING_WEIGHTS, len(opposition))):
            bat = self.bat_profile(batter)
            pair = self.h2h.get((batter, bowler), {"runs": 0, "balls": 0, "outs": 0, "dots": 0, "conceded": 0})
            exp_w = prof["wicket_rate"] * bat["out_rate"] / lg["wickets"]
            exp_d = prof["dot_rate"] * bat["dot_rate"] / lg["dots"]
            exp_r = prof["runs_per_ball"] * bat["runs_per_ball"] / lg["runs"]
            wicket += share * _shrink(pair["outs"], pair["balls"], exp_w, H2H_PRIOR_BALLS)
            dot += share * _shrink(pair["dots"], pair["balls"], exp_d, H2H_PRIOR_BALLS)
            runs += share * _shrink(pair["conceded"], pair["balls"], exp_r, H2H_PRIOR_BALLS)

        factors = self.venue_factors(venue)
        here = self.venue_bowl.get((venue, bowler), {"runs": 0, "balls": 0, "wickets": 0, "dots": 0, "matches": 0})
        wicket = _shrink(here["wickets"], here["balls"], wicket * factors["wickets"], VENUE_PRIOR_BALLS)
        dot = min(_shrink(here["dots"], here["balls"], dot * factors["dots"], VENUE_PRIOR_BALLS), 0.75)
        runs = _shrink(here["runs"], here["balls"], runs * factors["runs"], VENUE_PRIOR_BALLS)

        return {
            "player": bowler,
            "balls": balls,
            "exp_dots": balls * dot,
            "exp_wickets": balls * wicket,
            "exp_runs": balls * runs,
            "exp_econ": runs * 6,
            "career_econ": prof["econ"],
            "career_avg": prof["runs"] / prof["wickets"] if prof["wickets"] else None,
            "career_sr": prof["balls"] / prof["wickets"] if prof["wickets"] else None,
            "career_wickets": prof["wickets"],
            "career_dot_rate": prof["dots"] / prof["balls"] if prof["balls"] else None,
        }

    def project_batter(self, batter: str, share: float, attack: list[tuple[str, int]], venue: str) -> dict:
        """Expected runs for one batter against one bowling attack."""
        bat = self.bat_profile(batter)
        lg = self.league_rates()
        total_balls = sum(b for _, b in attack) or 1
        out = rpb = 0.0
        for bowler, balls in attack:
            prof = self.bowl_profile(bowler)
            pair = self.h2h.get((batter, bowler), {"runs": 0, "balls": 0, "outs": 0, "dots": 0, "conceded": 0})
            weight = balls / total_balls
            out += weight * _shrink(pair["outs"], pair["balls"], bat["out_rate"] * prof["wicket_rate"] / lg["wickets"], H2H_PRIOR_BALLS)
            rpb += weight * _shrink(pair["runs"], pair["balls"], bat["runs_per_ball"] * prof["runs_per_ball"] / lg["runs"], H2H_PRIOR_BALLS)

        factors = self.venue_factors(venue)
        here = self.venue_bat.get((venue, batter), {"runs": 0, "balls": 0, "outs": 0, "innings": 0})
        rpb = _shrink(here["runs"], here["balls"], rpb * factors["runs"], VENUE_PRIOR_BALLS)
        out = _shrink(here["outs"], here["balls"], out * factors["wickets"], VENUE_PRIOR_BALLS)
        exp_balls = min(share * 120, 1.0 / max(out, 1e-3))
        return {
            "player": batter,
            "career_avg": bat["runs"] / bat["outs"] if bat["outs"] else None,
            "career_sr": bat["runs"] / bat["balls"] * 100 if bat["balls"] else None,
            "career_runs": bat["runs"],
            "exp_sr": rpb * 100,
            "exp_balls": exp_balls,
            "exp_runs": exp_balls * rpb,
            "out_chance": 1.0 - (1.0 - out) ** exp_balls,
        }

    def project_innings(self, bowling_xi: list[str], batting_xi: list[str], venue: str) -> dict:
        order = self.batting_order(batting_xi)
        attack = self.bowling_attack(bowling_xi)
        bowlers = [self.project_bowler(p, balls, order, venue) for p, balls in attack]
        shares = _normalised(BATTING_WEIGHTS, len(order))
        batters = [self.project_batter(p, s, attack, venue) for p, s in zip(order, shares)]
        return {
            "bowlers": bowlers,
            "batters": batters,
            "dots": sum(b["exp_dots"] for b in bowlers),
            "wickets": sum(b["exp_wickets"] for b in bowlers),
            "runs": sum(b["exp_runs"] for b in bowlers),
        }

    # ── Head-to-head summary ──────────────────────────────────────────────────

    def h2h_net(self, batters: list[str], bowlers: list[str]) -> float:
        """Net BvB Impact Index across a batting order and attack, shrunk towards average."""
        net = balls = 0.0
        for batter in batters:
            for bowler in bowlers:
                pair = self.h2h.get((batter, bowler))
                if pair:
                    net += pair["runs"] - DISMISSAL_RUN_COST * pair["outs"]
                    balls += pair["balls"]
        return _shrink(net * 100, balls, H2H_NET_BENCHMARK, H2H_NET_PRIOR_BALLS)

    # ── Venue leaders ─────────────────────────────────────────────────────────

    def venue_batters(self, venue: str, players: list[str] | None = None, top: int = 5) -> list[dict]:
        """Actual runs, average and strike rate at a ground. Unshrunk, ranked by runs."""
        rows = []
        for (ground, player), rec in self.venue_bat.items():
            if ground != venue or rec["balls"] == 0 or (players is not None and player not in players):
                continue
            rows.append({
                "player": player, "innings": rec["innings"], "runs": rec["runs"],
                "avg": rec["runs"] / rec["outs"] if rec["outs"] else None,
                "sr": rec["runs"] / rec["balls"] * 100,
            })
        return sorted(rows, key=lambda r: -r["runs"])[:top]

    def venue_bowlers(self, venue: str, players: list[str] | None = None, top: int = 5) -> list[dict]:
        """Actual wickets, economy and dot balls at a ground. Unshrunk, ranked by wickets."""
        rows = []
        for (ground, player), rec in self.venue_bowl.items():
            if ground != venue or rec["balls"] == 0 or (players is not None and player not in players):
                continue
            rows.append({
                "player": player, "matches": rec["matches"], "wickets": rec["wickets"],
                "econ": rec["runs"] / rec["balls"] * 6, "dots": rec["dots"],
                "dot_rate": rec["dots"] / rec["balls"],
            })
        return sorted(rows, key=lambda r: (-r["wickets"], r["econ"]))[:top]

    # ── Team summaries ────────────────────────────────────────────────────────

    def team_batting(self, xi: list[str]) -> dict:
        order = self.batting_order(xi)
        shares = _normalised(BATTING_WEIGHTS, len(order))
        keys = ("avg", "sr", "pp_sr", "death_sr", "recent_sr", "boundary_rate")
        return {k: sum(s * self.bat_profile(p)[k] for p, s in zip(order, shares)) for k in keys}

    def team_bowling(self, xi: list[str]) -> dict:
        attack = self.bowling_attack(xi)
        total = sum(b for _, b in attack) or 1
        keys = ("econ", "wicket_rate", "dot_rate", "pp_econ", "death_econ")
        return {k: sum(b / total * self.bowl_profile(p)[k] for p, b in attack) for k in keys}

    def venue_form(self, xi: list[str], venue: str) -> tuple[float, float]:
        """Runs per ball above each player's own norm at this ground (bat, bowl)."""
        order = self.batting_order(xi)
        shares = _normalised(BATTING_WEIGHTS, len(order))
        bat_form = 0.0
        for player, share in zip(order, shares):
            norm = self.bat_profile(player)["runs_per_ball"]
            here = self.venue_bat.get((venue, player), {"runs": 0, "balls": 0})
            bat_form += share * (_shrink(here["runs"], here["balls"], norm, VENUE_PRIOR_BALLS) - norm)
        attack = self.bowling_attack(xi)
        total = sum(b for _, b in attack) or 1
        bowl_form = 0.0
        for player, balls in attack:
            norm = self.bowl_profile(player)["runs_per_ball"]
            here = self.venue_bowl.get((venue, player), {"runs": 0, "balls": 0})
            bowl_form += balls / total * (norm - _shrink(here["runs"], here["balls"], norm, VENUE_PRIOR_BALLS))
        return bat_form, bowl_form

    def team_venue_rate(self, team: str, venue: str) -> float:
        wins, played = self.team_venue.get((team, venue), [0, 0])
        return _shrink(wins, played, 0.5, TEAM_VENUE_PRIOR)

    def team_form(self, team: str) -> float:
        recent = self.team_results.get(team, [])[-TEAM_FORM_MATCHES:]
        return _shrink(sum(recent), len(recent), 0.5, TEAM_FORM_PRIOR)

    def is_home_ground(self, team: str, venue: str) -> float:
        """A ground counts as home when it hosted a large share of the team's recent matches."""
        recent = self.team_recent_venues.get(team, [])
        return float(len(recent) >= 7 and recent.count(venue) / len(recent) >= HOME_MIN_SHARE)

    # ── Feature row ───────────────────────────────────────────────────────────

    def features(self, team1: str, team2: str, xi1: list[str], xi2: list[str], venue: str,
                 toss_winner: str, toss_decision: str) -> dict:
        """Team 1 minus Team 2, oriented so a positive value always helps Team 1."""
        bat1, bat2 = self.team_batting(xi1), self.team_batting(xi2)
        bowl1, bowl2 = self.team_bowling(xi1), self.team_bowling(xi2)
        inn1 = self.project_innings(xi1, xi2, venue)  # Team 1 bowling
        inn2 = self.project_innings(xi2, xi1, venue)  # Team 2 bowling
        form1_bat, form1_bowl = self.venue_form(xi1, venue)
        form2_bat, form2_bowl = self.venue_form(xi2, venue)
        h2h1 = self.h2h_net(self.batting_order(xi1), [p for p, _ in self.bowling_attack(xi2)])
        h2h2 = self.h2h_net(self.batting_order(xi2), [p for p, _ in self.bowling_attack(xi1)])

        toss_sign = 1.0 if toss_winner == team1 else -1.0
        chase_edge = self.chase_rate(venue) - 0.5
        decision_edge = chase_edge if toss_decision == "field" else -chase_edge

        return {
            "bat_avg": bat1["avg"] - bat2["avg"],
            "bat_sr": bat1["sr"] - bat2["sr"],
            "bat_pp_sr": bat1["pp_sr"] - bat2["pp_sr"],
            "bat_death_sr": bat1["death_sr"] - bat2["death_sr"],
            "bat_boundary": bat1["boundary_rate"] - bat2["boundary_rate"],
            "bat_recent_sr": bat1["recent_sr"] - bat2["recent_sr"],
            "bowl_econ": bowl2["econ"] - bowl1["econ"],
            "bowl_wicket_rate": bowl1["wicket_rate"] - bowl2["wicket_rate"],
            "bowl_dot_rate": bowl1["dot_rate"] - bowl2["dot_rate"],
            "bowl_pp_econ": bowl2["pp_econ"] - bowl1["pp_econ"],
            "bowl_death_econ": bowl2["death_econ"] - bowl1["death_econ"],
            "h2h_net": h2h1 - h2h2,
            "proj_wickets": inn1["wickets"] - inn2["wickets"],
            "proj_dots": inn1["dots"] - inn2["dots"],
            "proj_runs": inn2["runs"] - inn1["runs"],
            "venue_bat_form": form1_bat - form2_bat,
            "venue_bowl_form": form1_bowl - form2_bowl,
            "team_venue": self.team_venue_rate(team1, venue) - self.team_venue_rate(team2, venue),
            "home_ground": self.is_home_ground(team1, venue) - self.is_home_ground(team2, venue),
            "team_form": self.team_form(team1) - self.team_form(team2),
            "toss_won": toss_sign,
            "toss_edge": toss_sign * decision_edge,
        }


def _role(player: str) -> str:
    return GLOBAL_PLAYER_REGISTRY.resolve(player).primary_role


def _new_bat() -> dict:
    return {
        "innings": 0, "runs": 0, "balls": 0, "outs": 0, "dots": 0, "boundaries": 0,
        "pp_runs": 0, "pp_balls": 0, "death_runs": 0, "death_balls": 0, "recent": [],
    }


def _new_bowl() -> dict:
    return {
        "matches": 0, "balls": 0, "runs": 0, "wickets": 0, "dots": 0,
        "pp_runs": 0, "pp_balls": 0, "death_runs": 0, "death_balls": 0,
    }


def _normalised(weights: list[float], n: int) -> list[float]:
    used = weights[:n]
    total = sum(used) or 1.0
    return [w / total for w in used]


# ── Line-up reconstruction for historical matches ─────────────────────────────

def appearances(match_deliveries: pd.DataFrame, team: str) -> list[str]:
    """Everyone seen playing for a team in a match, ordered by first appearance."""
    batting = match_deliveries[match_deliveries["batting_team"] == team]
    bowling = match_deliveries[match_deliveries["bowling_team"] == team]
    seen = pd.concat([batting["batter"], batting["non_striker"], bowling["bowler"]])
    return list(dict.fromkeys(seen.dropna().tolist()))


def reconstruct_xi(observed: list[str], previous: list[str], following: list[str]) -> list[str]:
    """
    Rebuild a full XI for a past match.

    The ball-by-ball data only lists players who batted or bowled, and a side that wins
    comfortably uses fewer batters, so the raw list gives away the result. Filling it from
    the team's neighbouring matches gives every side a full line-up however the game went.
    """
    xi = list(observed)
    for player in [p for p in previous if p in following] + previous + following:
        if len(xi) >= 11:
            break
        if player not in xi:
            xi.append(player)
    return xi


def iter_history(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Yield (match, match_deliveries, xi1, xi2) in date order with full line-ups."""
    by_match = {mid: grp for mid, grp in deliveries.groupby("match_id", sort=False)}
    ordered = matches[matches["id"].isin(by_match)].sort_values(["date", "id"])
    records = ordered.to_dict("records")

    team_games: dict[tuple, list] = {}
    for rec in records:
        for team in (rec["team1"], rec["team2"]):
            team_games.setdefault((rec["season"], team), []).append(
                (rec["id"], appearances(by_match[rec["id"]], team))
            )

    def xi_for(season, team, match_id) -> list[str]:
        games = team_games[(season, team)]
        index = next(i for i, (mid, _) in enumerate(games) if mid == match_id)
        previous = games[index - 1][1] if index > 0 else []
        following = games[index + 1][1] if index + 1 < len(games) else []
        return reconstruct_xi(games[index][1], previous, following)

    for rec in records:
        yield (
            rec, by_match[rec["id"]],
            xi_for(rec["season"], rec["team1"], rec["id"]),
            xi_for(rec["season"], rec["team2"], rec["id"]),
        )


def build_history(matches: pd.DataFrame, deliveries: pd.DataFrame) -> tuple[pd.DataFrame, MatchState]:
    """Replay every match. Each row is computed before that match joins the record."""
    state = MatchState()
    rows = []
    for rec, grp, xi1, xi2 in iter_history(matches, deliveries):
        row = state.features(rec["team1"], rec["team2"], xi1, xi2, rec["venue"],
                             rec["toss_winner"], rec["toss_decision"])
        row.update(match_id=rec["id"], season=rec["season"], date=rec["date"],
                   team1_won=int(rec["winner"] == rec["team1"]))
        rows.append(row)
        state.update(rec, grp)
    return pd.DataFrame(rows), state


# ── Model: weighted scorecard with a learned overall strength ─────────────────

def group_scores(rows: pd.DataFrame, scales: dict) -> pd.DataFrame:
    """One score per evidence group: the mean of its features in standard units."""
    return pd.DataFrame({
        group: sum(rows[f] / scales[f] for f in names) / len(names)
        for group, names in FEATURE_GROUPS.items()
    }, index=rows.index)


def fit_weights(scores: pd.DataFrame, y: pd.Series) -> dict:
    """
    Fit one non-negative strength for the whole scorecard, with no intercept.

    No intercept keeps P(A beats B) = 1 - P(B beats A). Each match is counted from both
    sides, so neither team slot carries meaning.
    """
    combined = sum(scores[group].to_numpy() * weight for group, weight in RELATIVE_WEIGHTS.items())
    x = np.concatenate([combined, -combined])
    target = np.concatenate([2.0 * y.to_numpy() - 1.0, 1.0 - 2.0 * y.to_numpy()])

    def loss(strength):
        margin = target * x * strength[0]
        gradient = -(x * target / (1.0 + np.exp(margin))).sum()
        return np.logaddexp(0.0, -margin).sum(), np.array([gradient])

    result = minimize(loss, np.array([0.05]), jac=True, method="L-BFGS-B", bounds=[(0.0, None)])
    return {group: float(result.x[0] * weight) for group, weight in RELATIVE_WEIGHTS.items()}


def predict_logit(scores: pd.DataFrame, weights: dict) -> np.ndarray:
    return sum(scores[group].to_numpy() * weight for group, weight in weights.items())


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))


# ── Captains ──────────────────────────────────────────────────────────────────

def captain_logit(record1: dict | None, record2: dict | None) -> float:
    """Small, capped edge from captaincy win rates shrunk towards 50%."""
    def rate(record):
        if not record:
            return 0.5
        return _shrink(record["wins"], record["played"], 0.5, CAPTAIN_PRIOR_MATCHES)

    edge = CAPTAIN_LOGIT_WEIGHT * (rate(record1) - rate(record2))
    return float(np.clip(edge, -CAPTAIN_LOGIT_CAP, CAPTAIN_LOGIT_CAP))


# ── Live prediction ───────────────────────────────────────────────────────────

def load_engine(path: Path = ENGINE_PATH) -> dict | None:
    return joblib.load(path) if path.exists() else None


def predict_match(bundle: dict, state: MatchState, team1: str, team2: str, xi1: list[str], xi2: list[str],
                  venue: str, toss_winner: str, toss_decision: str,
                  captain1: dict | None = None, captain2: dict | None = None) -> dict:
    """Return Team 1's win probability and every factor's share of it."""
    row = pd.DataFrame([state.features(team1, team2, xi1, xi2, venue, toss_winner, toss_decision)])
    scores = group_scores(row, bundle["scales"]).iloc[0]
    contributions = {group: float(scores[group] * bundle["weights"][group]) for group in scores.index}
    contributions["Captain record"] = captain_logit(captain1, captain2)

    logit = sum(contributions.values())
    probability = float(sigmoid(logit))
    points = {}
    for group, value in contributions.items():
        # Split the distance from 50% between factors in proportion to their logit share.
        points[group] = value / logit * (probability - 0.5) * 100 if abs(logit) > 1e-9 else value * 25
    return {
        "team1_prob": probability,
        "logit": logit,
        "contributions": contributions,
        "points": points,
        "team1_bowling": state.project_innings(xi1, xi2, venue),
        "team2_bowling": state.project_innings(xi2, xi1, venue),
    }


def confidence_label(win_probability: float) -> str:
    """Bands fit the backtested range, where picks rarely pass 60%."""
    if win_probability >= 0.57:
        return "Clear edge"
    if win_probability >= 0.53:
        return "Slight edge"
    return "Toss-up"
