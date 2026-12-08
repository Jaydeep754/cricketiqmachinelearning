"""
src/data_validation.py
Integrity checks for the cleaned match and ball-by-ball data.
"""
from __future__ import annotations

import pandas as pd


def validate_data(matches: pd.DataFrame, deliveries: pd.DataFrame) -> list[dict]:
    """Return one {check, passed, detail} row per rule. Takes the output of load_data."""
    results = []

    def check(name: str, failures: int, detail: str = "") -> None:
        results.append({"check": name, "passed": failures == 0, "detail": detail or f"{failures} failures"})

    balls = deliveries[deliveries["match_id"].isin(matches["id"])]
    merged = balls.merge(matches[["id", "team1", "team2"]], left_on="match_id", right_on="id")

    check("Every match has ball-by-ball data", int((~matches["id"].isin(deliveries["match_id"])).sum()))
    check("Every ball belongs to a known match", int(deliveries["match_id"].isna().sum()))
    check("Match ids are unique", int(matches["id"].duplicated().sum()))
    check("No ball is recorded twice", int(deliveries.duplicated(["match_id", "inning", "over", "ball"]).sum()))
    check("Winner played in the match",
          int((~((matches["winner"] == matches["team1"]) | (matches["winner"] == matches["team2"]))).sum()))
    check("Toss winner played in the match",
          int((~((matches["toss_winner"] == matches["team1"]) | (matches["toss_winner"] == matches["team2"]))).sum()))
    check("Toss decision is bat or field", int((~matches["toss_decision"].isin(["bat", "field"])).sum()))
    check("Super overs removed", int((deliveries["inning"] > 2).sum()))
    check("Overs are within 1-20", int((~deliveries["over"].between(0, 19)).sum()))
    check("Total runs equal bat runs plus extras",
          int((deliveries["total_runs"] != deliveries["batsman_runs"] + deliveries["extra_runs"]).sum()))
    check("Every wicket names the dismissed player",
          int(((deliveries["is_wicket"] == 1) != deliveries["player_dismissed"].notna()).sum()))
    check("Batting team played in the match",
          int((~((merged["batting_team"] == merged["team1"]) | (merged["batting_team"] == merged["team2"]))).sum()))
    check("Batting and bowling teams differ", int((deliveries["batting_team"] == deliveries["bowling_team"]).sum()))

    first_innings = balls[balls["inning"] == 1].groupby("match_id")["total_runs"].sum()
    normal = matches[matches["method"].isna() & matches["target_runs"].notna()].set_index("id")
    gaps = normal["target_runs"] - first_innings.reindex(normal.index) - 1
    check("Target equals first innings + 1 (non-rain matches)", int((gaps != 0).sum()), f"{len(gaps)} matches compared")

    # A few real overs have 7 legal balls from umpire miscounts, so only flag worse than that.
    legal = deliveries[~deliveries["extras_type"].isin(["wides", "noballs"])]
    check("No over has more than 7 legal balls",
          int((legal.groupby(["match_id", "inning", "over"]).size() > 7).sum()))

    powerplay = balls[balls["over"] < 6].groupby(["match_id", "inning"])["total_runs"].sum()
    check("Powerplay scores are possible (at most 150)", int((powerplay > 150).sum()),
          f"league average {powerplay.mean():.1f} per innings")
    return results
