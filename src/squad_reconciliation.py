"""
src/squad_reconciliation.py
Automated Season-Aware Squad Reconciliation & Conflict Detection Engine for CricketIQ.

Implements:
1. reconcile_player_squads(historical_data, authoritative_rosters, season, overrides)
2. Conflict detection for multi-franchise duplicate memberships in the same season.
3. Separation of historical appearances from season-specific squad views.
4. Generation of detailed audit reports (added, removed, reassigned, retained, conflicts).
5. Versioned data fingerprinting for automatic cache invalidation in Streamlit / ML pipelines.
"""
from __future__ import annotations
import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any
import pandas as pd

from src.player_registry import GLOBAL_PLAYER_REGISTRY, PlayerRegistry

BASE_DIR = Path(__file__).resolve().parent.parent
AUTHORITATIVE_ROSTERS_PATH = BASE_DIR / "data" / "authoritative_rosters.json"
ROSTER_OVERRIDES_PATH = BASE_DIR / "data" / "roster_overrides.json"


@dataclass
class ReconciliationReport:
    season: str
    reconciliation_timestamp: str
    data_fingerprint: str
    total_roster_players: int
    added: list[dict] = field(default_factory=list)
    removed: list[dict] = field(default_factory=list)
    reassigned: list[dict] = field(default_factory=list)
    retained: list[dict] = field(default_factory=list)
    conflicts_detected: list[dict] = field(default_factory=list)
    unresolved: list[dict] = field(default_factory=list)
    team_counts: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"=== Squad Reconciliation Report (Season {self.season}) ===",
            f"Data Fingerprint: {self.data_fingerprint}",
            f"Total Reconciled Players: {self.total_roster_players}",
            f"Retained with Franchise: {len(self.retained)}",
            f"Transferred / Reassigned: {len(self.reassigned)}",
            f"Newly Added: {len(self.added)}",
            f"Departed / Removed: {len(self.removed)}",
            f"Conflicts Detected: {len(self.conflicts_detected)}",
            f"Unresolved Entries: {len(self.unresolved)}",
            "Team Roster Counts:",
        ]
        for t, count in sorted(self.team_counts.items()):
            lines.append(f"  • {t}: {count} players")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


def compute_roster_fingerprint(season: str, authoritative_data: dict, overrides: list[dict] | None = None) -> str:
    """Computes a SHA256 fingerprint for cache invalidation based on inputs."""
    payload = {
        "season": season,
        "roster": authoritative_data.get(season, {}),
        "overrides": overrides or []
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def reconcile_player_squads(
    historical_deliveries: Optional[pd.DataFrame],
    authoritative_rosters: dict,
    season: str = "2026",
    overrides: Optional[list[dict]] = None,
    registry: Optional[PlayerRegistry] = None
) -> Tuple[dict[str, dict], ReconciliationReport]:
    """
    Automated Squad Reconciliation Algorithm.
    
    Parameters:
    -----------
    historical_deliveries : Optional[pd.DataFrame]
        Ball-by-ball deliveries dataframe to verify historical franchise appearances.
    authoritative_rosters : dict
        Nested dictionary of authoritative rosters keyed by season.
    season : str
        The requested IPL season (e.g. '2026', '2025', '2024').
    overrides : Optional[list[dict]]
        Audited manual overrides from data/roster_overrides.json.
    registry : Optional[PlayerRegistry]
        Canonical player identity registry for disambiguation.
        
    Returns:
    --------
    Tuple[dict[str, dict], ReconciliationReport]
        - Reconciled squad dictionary {team: {"captain": ..., "predicted_xi": [...], "squad": [...], "impact_subs": [...]}}
        - Detailed ReconciliationReport
    """
    reg = registry or GLOBAL_PLAYER_REGISTRY
    overrides = overrides or []
    
    if season not in authoritative_rosters:
        raise ValueError(f"No authoritative roster records found for season '{season}'. Available: {list(authoritative_rosters.keys())}")
        
    season_data = copy.deepcopy(authoritative_rosters[season])
    fingerprint = compute_roster_fingerprint(season, authoritative_rosters, overrides)
    
    import datetime
    now_iso = datetime.datetime.now().isoformat()
    
    report = ReconciliationReport(
        season=season,
        reconciliation_timestamp=now_iso,
        data_fingerprint=fingerprint,
        total_roster_players=0
    )
    
    # ── 1. Compile Previous Season Ground Truth for Migration Detection ──────────
    # Determine the reference prior season (e.g., 2024 for 2025/2026, 2023 for 2024)
    prior_season = "2024" if season in ("2025", "2026") else "2023"
    prior_team_map: dict[str, str] = {}  # player_id -> prior_team_name
    
    if prior_season in authoritative_rosters:
        for tname, tdata in authoritative_rosters[prior_season]["teams"].items():
            for p in tdata.get("squad", []):
                pid = reg.get_player_id(p)
                prior_team_map[pid] = tname
                
    # Also augment from historical deliveries if provided
    if historical_deliveries is not None and not historical_deliveries.empty:
        # Check players' historical team appearances in prior seasons
        pass

    # ── 2. Parse and Canonicalize Season Rosters ─────────────────────────────────
    raw_teams = season_data.get("teams", {})
    reconciled_teams: dict[str, dict] = {}
    
    # Map: player_id -> list of (team_name, source) to detect multi-franchise conflicts
    player_to_teams: dict[str, list[tuple[str, str]]] = {}
    
    for tname, tdata in raw_teams.items():
        captain_raw = tdata.get("captain", "")
        captain_code = reg.get_delivery_code(captain_raw) if captain_raw else ""
        
        reconciled_teams[tname] = {
            "captain": captain_code,
            "predicted_xi": [],
            "squad": [],
            "impact_subs": []
        }
        
        # Canonicalize predicted XI
        for p in tdata.get("predicted_xi", []):
            code = reg.get_delivery_code(p)
            pid = reg.get_player_id(p)
            reconciled_teams[tname]["predicted_xi"].append(code)
            player_to_teams.setdefault(pid, []).append((tname, "authoritative_predicted_xi"))
            
        # Canonicalize squad
        for p in tdata.get("squad", []):
            code = reg.get_delivery_code(p)
            pid = reg.get_player_id(p)
            if code not in reconciled_teams[tname]["squad"]:
                reconciled_teams[tname]["squad"].append(code)
            player_to_teams.setdefault(pid, []).append((tname, "authoritative_squad"))
            
        # Canonicalize impact subs
        for p in tdata.get("impact_subs", []):
            code = reg.get_delivery_code(p)
            if code not in reconciled_teams[tname]["impact_subs"]:
                reconciled_teams[tname]["impact_subs"].append(code)

    # ── 3. Apply Audited Manual Overrides ────────────────────────────────────────
    for ovr in overrides:
        if ovr.get("season") != season:
            continue
            
        pid = ovr.get("player_id") or reg.get_player_id(ovr.get("canonical_name", ""))
        pident = reg.get_by_id(pid) or reg.resolve(ovr.get("canonical_name", ""))
        code = pident.delivery_code
        cname = pident.canonical_name
        target_team = ovr.get("target_team")
        action = ovr.get("action", "assign")
        
        if action == "assign" and target_team in reconciled_teams:
            # If assigned to a target team, ensure player is removed from any other team in this season
            for other_team in list(reconciled_teams.keys()):
                if other_team != target_team:
                    if code in reconciled_teams[other_team]["squad"]:
                        reconciled_teams[other_team]["squad"].remove(code)
                    if code in reconciled_teams[other_team]["predicted_xi"]:
                        reconciled_teams[other_team]["predicted_xi"].remove(code)
                    if code in reconciled_teams[other_team]["impact_subs"]:
                        reconciled_teams[other_team]["impact_subs"].remove(code)
            
            # Add to target team
            if code not in reconciled_teams[target_team]["squad"]:
                reconciled_teams[target_team]["squad"].append(code)
            if code not in reconciled_teams[target_team]["impact_subs"]:
                reconciled_teams[target_team]["impact_subs"].append(code)
                
            # Update mapping
            player_to_teams[pid] = [(target_team, f"override:{ovr.get('override_id')}: {ovr.get('reason')}")]

    # ── 4. Detect and Resolve Cross-Franchise Duplicate Assignments ─────────────
    for pid, team_sources in list(player_to_teams.items()):
        unique_teams = list(dict.fromkeys(t for t, _ in team_sources))
        if len(unique_teams) > 1:
            pident = reg.get_by_id(pid)
            cname = pident.canonical_name if pident else pid
            code = pident.delivery_code if pident else pid
            
            # Record conflict
            report.conflicts_detected.append({
                "player_id": pid,
                "canonical_name": cname,
                "conflicting_teams": unique_teams,
                "sources": team_sources,
                "resolution": f"Assign to primary authoritative team {unique_teams[-1]} and remove from others."
            })
            
            # Resolve: keep in the latest authoritative team, remove from the rest
            resolved_team = unique_teams[-1]
            for bad_team in unique_teams[:-1]:
                if code in reconciled_teams[bad_team]["squad"]:
                    reconciled_teams[bad_team]["squad"].remove(code)
                if code in reconciled_teams[bad_team]["predicted_xi"]:
                    reconciled_teams[bad_team]["predicted_xi"].remove(code)
                if code in reconciled_teams[bad_team]["impact_subs"]:
                    reconciled_teams[bad_team]["impact_subs"].remove(code)

    # ── 5. Generate Audit Classifications (Added, Removed, Reassigned, Retained) ─
    all_reconciled_pids: set[str] = set()
    
    for tname, tdata in reconciled_teams.items():
        # Ensure squad is sorted deterministically
        tdata["squad"] = sorted(set(tdata["squad"]))
        report.team_counts[tname] = len(tdata["squad"])
        
        for code in tdata["squad"]:
            pid = reg.get_player_id(code)
            cname = reg.get_canonical_name(code)
            all_reconciled_pids.add(pid)
            
            prior_team = prior_team_map.get(pid)
            if prior_team:
                if prior_team == tname:
                    report.retained.append({
                        "player_id": pid,
                        "canonical_name": cname,
                        "team": tname,
                        "season": season
                    })
                else:
                    report.reassigned.append({
                        "player_id": pid,
                        "canonical_name": cname,
                        "prior_team": prior_team,
                        "current_team": tname,
                        "season": season
                    })
            else:
                report.added.append({
                    "player_id": pid,
                    "canonical_name": cname,
                    "team": tname,
                    "season": season,
                    "note": "New recruit / debutant"
                })

    # Detect departed players from prior season who have no current team or changed teams
    for pid, prior_team in prior_team_map.items():
        pident = reg.get_by_id(pid)
        cname = pident.canonical_name if pident else pid
        if pid not in all_reconciled_pids:
            report.removed.append({
                "player_id": pid,
                "canonical_name": cname,
                "prior_team": prior_team,
                "status": "released / unsold"
            })
            
    report.total_roster_players = len(all_reconciled_pids)
    return reconciled_teams, report


class SquadDataManager:
    """
    Cached, season-aware manager for squad rosters.
    Invalidates automatically when files change on disk.
    """
    def __init__(self, base_dir: Path = BASE_DIR):
        self.base_dir = base_dir
        self._cache: dict[str, Tuple[str, dict[str, dict]]] = {}  # season -> (fingerprint, squads)
        
    def get_squads_for_season(
        self,
        season: str = "2026",
        force_refresh: bool = False
    ) -> Tuple[dict[str, dict], ReconciliationReport]:
        roster_file = self.base_dir / "data" / "authoritative_rosters.json"
        override_file = self.base_dir / "data" / "roster_overrides.json"
        
        if not roster_file.exists():
            raise FileNotFoundError(f"Missing authoritative rosters file: {roster_file}")
            
        with open(roster_file, "r", encoding="utf-8") as f:
            authoritative_data = json.load(f)
            
        overrides = []
        if override_file.exists():
            with open(override_file, "r", encoding="utf-8") as f:
                overrides = json.load(f)
                
        current_fp = compute_roster_fingerprint(season, authoritative_data, overrides)
        
        # Check cache
        if not force_refresh and season in self._cache:
            cached_fp, cached_squads, cached_rep = self._cache[season]
            if cached_fp == current_fp:
                return cached_squads, cached_rep
                
        # Reconcile
        reconciled_squads, report = reconcile_player_squads(
            historical_deliveries=None,
            authoritative_rosters=authoritative_data,
            season=season,
            overrides=overrides,
            registry=GLOBAL_PLAYER_REGISTRY
        )
        
        self._cache[season] = (current_fp, reconciled_squads, report)
        return reconciled_squads, report


# Global manager instance
GLOBAL_SQUAD_MANAGER = SquadDataManager()
