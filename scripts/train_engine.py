"""
scripts/train_engine.py
Backtests the match engine on later seasons and saves models/cricketiq_engine.pkl.

Usage: python scripts/train_engine.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import load_data
from src.data_validation import validate_data
from src.match_engine import (
    ALL_RAW_FEATURES, ENGINE_PATH, FEATURE_GROUPS, build_history, fit_weights,
    group_scores, predict_logit, sigmoid,
)

TRAIN_FROM_DATE = "2009-01-01"  # The 2008 rows have no player history behind them.


def fit_on(rows: pd.DataFrame) -> tuple[dict, dict]:
    scales = {f: float(rows[f].std()) or 1.0 for f in ALL_RAW_FEATURES}
    return fit_weights(group_scores(rows, scales), rows["team1_won"]), scales


def evaluate(rows: pd.DataFrame, weights: dict, scales: dict) -> dict:
    probs = sigmoid(predict_logit(group_scores(rows, scales), weights))
    y = rows["team1_won"]
    return {
        "matches": len(rows),
        "accuracy": float(accuracy_score(y, probs >= 0.5)),
        "log_loss": float(log_loss(y, probs, labels=[0, 1])),
        "brier": float(brier_score_loss(y, probs)),
        "roc_auc": float(roc_auc_score(y, probs)),
        "high_confidence_share": float(((probs >= 0.65) | (probs <= 0.35)).mean()),
    }


def main() -> None:
    matches, deliveries = load_data(BASE_DIR)
    failed = [row["check"] for row in validate_data(matches, deliveries) if not row["passed"]]
    if failed:
        raise SystemExit(f"Data validation failed: {failed}")

    history, final_state = build_history(matches, deliveries)
    history = history[history["date"] >= TRAIN_FROM_DATE].copy()
    year = history["date"].dt.year

    # Single held-out season, model fitted before it was seen.
    weights, scales = fit_on(history[year <= 2023])
    test_metrics = evaluate(history[year == 2024], weights, scales)
    print("Test 2024:", {k: round(v, 3) for k, v in test_metrics.items()})

    # Walk-forward: each season predicted by a model trained only on earlier seasons.
    walk_rows = []
    predictions = []
    for season_year in range(2016, 2025):
        past = history[year < season_year]
        current = history[year == season_year]
        w, s = fit_on(past)
        walk_rows.append({"season": season_year, **evaluate(current, w, s)})
        predictions.append(pd.DataFrame({
            "prob": sigmoid(predict_logit(group_scores(current, s), w)),
            "won": current["team1_won"].to_numpy(),
        }))
    walk_df = pd.DataFrame(walk_rows)
    all_preds = pd.concat(predictions, ignore_index=True)
    walk_forward = {
        "matches": len(all_preds),
        "accuracy": float(accuracy_score(all_preds["won"], all_preds["prob"] >= 0.5)),
        "log_loss": float(log_loss(all_preds["won"], all_preds["prob"])),
        "roc_auc": float(roc_auc_score(all_preds["won"], all_preds["prob"])),
    }
    print(walk_df[["season", "matches", "accuracy", "log_loss", "roc_auc"]].round(3).to_string(index=False))
    print("Walk-forward 2016-2024:", {k: round(v, 3) for k, v in walk_forward.items()})

    # Is a stated 60% actually right about 60% of the time?
    confident = all_preds.assign(pick=np.maximum(all_preds["prob"], 1 - all_preds["prob"]))
    confident["correct"] = (all_preds["prob"] >= 0.5).astype(int) == all_preds["won"]
    calibration = confident.groupby(pd.cut(confident["pick"], [0.5, 0.55, 0.6, 0.65, 1.0]), observed=True).agg(
        matches=("correct", "size"), stated=("pick", "mean"), actual=("correct", "mean"),
    )
    print(calibration.round(3).to_string())

    # Final model for the app uses every season.
    final_weights, final_scales = fit_on(history)
    print("Final weights:", {k: round(v, 3) for k, v in final_weights.items()})

    bundle = {
        "model_name": "CricketIQ Match Engine",
        "weights": final_weights,
        "scales": final_scales,
        "feature_groups": FEATURE_GROUPS,
        "state": final_state,
        "test_2024": test_metrics,
        "walk_forward": walk_forward,
        "walk_forward_by_season": walk_rows,
    }
    ENGINE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, ENGINE_PATH)
    print(f"Saved {ENGINE_PATH}")


if __name__ == "__main__":
    main()
