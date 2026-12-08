"""
src/squad_data.py
Season-Aware Squad Access Layer for CricketIQ.
Connects directly to the automated SquadReconciliationEngine to deliver verified,
leakage-free playing rosters across all IPL seasons (2024, 2025, 2026).
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

from src.data_loader import CURRENT_TEAMS
from src.squad_reconciliation import GLOBAL_SQUAD_MANAGER, ReconciliationReport


def get_squad_data(
    base_dir: Optional[Path] = None,
    season: str = "2026",
    force_refresh: bool = False
) -> dict[str, dict]:
    """
    Returns confirmed IPL squad rosters and projected starting XIs for the specified season.
    Reconciled against authoritative sources and audited overrides with zero cross-season contamination.
    
    Structure:
    team_name -> {
        "last_xi": list of delivery codes,
        "squad": list of delivery codes,
        "impact_subs": list of delivery codes,
        "captain": delivery code
    }
    """
    squads, _ = GLOBAL_SQUAD_MANAGER.get_squads_for_season(season=season, force_refresh=force_refresh)
    return {
        team: {
            "last_xi": squads.get(team, {}).get("predicted_xi", []),
            "squad": squads.get(team, {}).get("squad", []),
            "impact_subs": squads.get(team, {}).get("impact_subs", []),
            "captain": squads.get(team, {}).get("captain", ""),
        }
        for team in CURRENT_TEAMS
    }


def get_squad_reconciliation_report(season: str = "2026") -> ReconciliationReport:
    """Returns the comprehensive reconciliation audit report for the season."""
    _, report = GLOBAL_SQUAD_MANAGER.get_squads_for_season(season=season)
    return report
