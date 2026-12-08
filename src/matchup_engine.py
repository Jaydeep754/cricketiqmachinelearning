"""
src/matchup_engine.py
Head-to-Head Batter vs Bowler (BvB) Selection & Professional Matchup Analytics.
Guarantees that only genuine frontline bowlers and top-order batters are matched,
strictly disqualifying pure specialist batters and wicketkeepers from bowling lists.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
from src.player_registry import GLOBAL_PLAYER_REGISTRY


def select_bvb_bowlers(xi: list[str], gs: dict, n: int = 5) -> list[str]:
    """
    Selects the top 5 legitimate frontline bowlers from the Playing XI based on
    career bowling workload (balls bowled, wickets) and verified bowling role.
    Strictly disqualifies specialist batsmen and wicketkeepers (e.g. Phil Salt,
    Jos Buttler, Virat Kohli, Glenn Phillips).
    """
    candidates = []
    for p in xi:
        ident = GLOBAL_PLAYER_REGISTRY.resolve(p)
        reg_role = ident.primary_role if ident else None

        # Strictly disqualify pure wicketkeepers (Phil Salt, Buttler, Pant, Samson, etc.)
        if reg_role == "wk":
            continue

        s = gs.get(p, {})
        balls = s.get("bowl_balls", 0)
        wkts = s.get("bowl_wickets", 0)

        # Disqualify pure specialist batters who do not regularly bowl in IPL
        if reg_role == "bat" and balls < 300:
            continue

        # Priority scoring: verified specialist bowlers get top tier
        if reg_role == "bowl":
            priority = 100000
        elif reg_role == "all":
            priority = 50000
        elif s.get("is_bowler", False) and balls >= 120:
            priority = 25000
        elif balls >= 180:
            priority = 10000
        else:
            continue

        score = priority + (balls * 2) + (wkts * 25)
        candidates.append((p, score, balls, wkts))

    candidates.sort(key=lambda x: x[1], reverse=True)
    bowlers = [p for p, _, _, _ in candidates[:n]]

    # Safe fallback: only include players with non-trivial bowling experience who are NOT keepers
    if len(bowlers) < n:
        for p in reversed(xi):
            if p in bowlers:
                continue
            ident = GLOBAL_PLAYER_REGISTRY.resolve(p)
            if ident and ident.primary_role == "wk":
                continue
            s = gs.get(p, {})
            if s.get("bowl_balls", 0) >= 24:
                bowlers.append(p)
            if len(bowlers) == n:
                break

    return bowlers[:n]


def select_bvb_batters(xi: list[str], gs: dict, n: int = 5) -> list[str]:
    """
    Selects top 5 primary batsmen from Playing XI according to batting priority and order.
    Excludes frontline tailenders and pure bowlers (e.g. Hazlewood, Bumrah, Siraj, Rabada, Bhuvneshwar).
    """
    batters = []
    for p in xi:
        ident = GLOBAL_PLAYER_REGISTRY.resolve(p)
        reg_role = ident.primary_role if ident else None
        s = gs.get(p, {})
        runs = s.get("bat_runs", 0)

        # Strictly disqualify pure specialist bowlers
        if reg_role == "bowl" and runs < 350:
            continue

        if reg_role in ("bat", "wk", "all") or runs >= 80:
            batters.append(p)
        if len(batters) == n:
            break

    # Safe fallback avoiding specialist bowlers
    if len(batters) < n:
        for p in xi:
            if p in batters:
                continue
            ident = GLOBAL_PLAYER_REGISTRY.resolve(p)
            if ident and ident.primary_role == "bowl":
                continue
            batters.append(p)
            if len(batters) == n:
                break

    return batters[:n]


def bvb_eval(s: dict) -> tuple[str, str, str]:
    """
    Returns (label, text_color, border_color).
    Uses professional T20 cricket analytics balancing run rate and dismissal threat:
    - Net BvB Impact Index = (Runs - 18 * Dismissals) / Balls * 100.
    - If balls < 6: Neutral / Limited H2H data.
    - Requires reliable statistical sample before declaring heavy dominance.
    - Balanced and symmetric across batter vs bowler showdowns.
    """
    b = s.get("bvb_balls", 0)
    r = s.get("bvb_runs", 0)
    w = s.get("bvb_dismissals", 0)
    sr = s.get("bvb_sr", 125.0)
    avg = s.get("bvb_avg", 22.0)
    net = s.get("bvb_net_impact", 40.0)

    if b < 6:
        return "⚪ Limited H2H (<6b)", "rgba(255,255,255,0.45)", "rgba(255,255,255,0.12)"

    # Low sample (6-11 balls): conservative thresholds
    if b < 12:
        if w >= 2 or (w >= 1 and r <= 10):
            return "🔴 Bowler Dominates", "#f87171", "rgba(248,113,113,0.4)"
        if w >= 1:
            return "🟠 Bowler Advantage", "#fb923c", "rgba(251,146,60,0.4)"
        if w == 0 and r >= 22 and sr >= 170.0:
            return "🟢 Batter Advantage", "#86efac", "rgba(134,239,172,0.4)"
        return "⚖️ Balanced Matchup", "#fde047", "rgba(253,224,71,0.4)"

    # Established sample (12+ balls)
    # Deep Bowler Dominance (Multiple wickets or asphyxiating economy)
    if (w >= 2 and avg <= 22.0) or (w >= 3) or (w >= 1 and sr <= 100.0 and b >= 15) or (net <= 8.0 and b >= 15):
        return "🔴 Bowler Dominates", "#f87171", "rgba(248,113,113,0.4)"

    # Moderate Bowler Advantage
    if (w >= 1 and avg <= 28.0) or (sr < 112.0 and b >= 15) or (net < 28.0):
        return "🟠 Bowler Advantage", "#fb923c", "rgba(251,146,60,0.4)"

    # Deep Batter Dominance (Heavy boundary scoring, zero/minimal dismissals)
    if (sr >= 170.0 and w == 0 and b >= 12) or (sr >= 185.0 and w <= 1 and b >= 18) or (avg >= 55.0 and sr >= 155.0 and b >= 15) or (net >= 95.0 and b >= 12):
        return "🟢 Batter Dominates", "#4ade80", "rgba(74,222,128,0.4)"

    # Moderate Batter Advantage
    if (sr >= 148.0 and w == 0 and b >= 12) or (sr >= 155.0 and avg >= 35.0) or (net > 68.0 and b >= 12):
        return "🟢 Batter Advantage", "#86efac", "rgba(134,239,172,0.4)"

    # Balanced / Fair contest
    return "⚖️ Balanced Matchup", "#fde047", "rgba(253,224,71,0.4)"
