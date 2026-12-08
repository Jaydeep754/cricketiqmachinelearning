"""
src/captain_records.py
IPL captaincy records for 2008-2026, from data/captain_records.json.

The ball-by-ball data has no captain column and stops at 2024, so these totals come from
an external table. See the file's "source" field. Super-over results count as ties.
"""
from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RECORDS_PATH = BASE_DIR / "data" / "captain_records.json"


def load_captain_table(path: Path = RECORDS_PATH) -> list[dict]:
    """Every captain in the file, most matches first, with win_rate added."""
    with open(path, "r", encoding="utf-8") as f:
        captains = json.load(f)["captains"]
    for captain in captains:
        captain["win_rate"] = captain["wins"] / captain["played"]
    return sorted(captains, key=lambda c: (-c["played"], -c["wins"], c["name"]))


def load_captain_records(path: Path = RECORDS_PATH) -> dict[str, dict]:
    """Captain records keyed by the player name used in the squads and deliveries data."""
    return {captain["code"]: captain for captain in load_captain_table(path)}
