"""Train supervised and anomaly-based UPI fraud models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "transactions.csv"
XGB_MODEL_PATH = BASE_DIR / "xgb_model.joblib"
ISO_MODEL_PATH = BASE_DIR / "iso_model.joblib"
FEATURES_PATH = BASE_DIR / "features.json"

FEATURES = [
    "amount",
    "hour",
    "is_new_device",
    "is_vpn",
    "is_active_call",
    "is_vpa_pasted",
    "app_switches",
    "pause_sec",
    "txn_count_10m",
    "amt_zscore",
    "is_new_payee",
]

XGB_WEIGHT = 0.65
ISO_WEIGHT = 0.35
DECISION_THRESHOLD = 0.5
EDGE_HIGH_AMOUNT = 10_000.0


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    required_columns = set(FEATURES) | {"is_fraud", "wave"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    return df


def compute_metrics(
    scores: np.ndarray,
    y: np.ndarray,
    wave: np.ndarray,
    edge_mask: np.ndarray,
) -> dict[str, float]:
    seen_eval_mask = np.isin(wave, [0, 1, 2])
    unseen_eval_mask = np.isin(wave, [0, 3, 4])
    seen_attack_mask = np.isin(wave, [1, 2])
    unseen_attack_mask = np.isin(wave, [3, 4])

    edge_fpr = (
        float(np.mean(scores[edge_mask] >= DECISION_THRESHOLD))
        if np.any(edge_mask)
        else float("nan")
    )

    return {
        "seen_pr_auc": float(
            average_precision_score(
                y[seen_eval_mask],
                scores[seen_eval_mask],
            )
        ),
        "seen_recall": float(
            np.mean(scores[seen_attack_mask] >= DECISION_THRESHOLD)
        ),
        "unseen_pr_auc": float(
            average_precision_score(
                y[unseen_eval_mask],
                scores[unseen_eval_mask],
            )
        ),
        "unseen_recall": float(
            np.mean(scores[unseen_attack_mask] >= DECISION_THRESHOLD)
        ),
        "edge_fpr": edge_fpr,
    }


def main() -> None:
    df = load_data()

    X = df[FEATURES].astype(float)
    y = df["is_fraud"].to_numpy(dtype=int)
    wave = df["wave"].to_numpy(dtype=int)

    seen_train_mask = np.isin(wave, [0, 1, 2])
    legit_mask = wave == 0

    X_seen_train = X.loc[seen_train_mask]
    y_seen_train = y[seen_train_mask]
    X_legit = X.loc[legit_mask]

    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )
    xgb_model.fit(X_seen_train, y_seen_train)

    iso_model = IsolationForest(contamination=0.05, random_state=42)
    iso_model.fit(X_legit)

    iso_scores = iso_model.score_samples(X_legit)
    iso_min = float(iso_scores.min())
    iso_max = float(iso_scores.max())

    iso_raw_all = iso_model.score_samples(X)
    norm_iso = np.clip(
        (iso_max - iso_raw_all) / (iso_max - iso_min + 1e-9),
        0.0,
        1.0,
    )

    positive_class_index = int(np.flatnonzero(xgb_model.classes_ == 1)[0])
    xgb_prob = xgb_model.predict_proba(X)[:, positive_class_index]
    hybrid_score = np.clip(
        XGB_WEIGHT * xgb_prob + ISO_WEIGHT * norm_iso,
        0.0,
        1.0,
    )

    legit_edge_mask = legit_mask & (
        (df["is_new_payee"].to_numpy(dtype=int) == 1)
        | (
            (df["amount"].to_numpy(dtype=float) >= EDGE_HIGH_AMOUNT)
            & (df["is_new_device"].to_numpy(dtype=int) == 0)
        )
    )

    xgb_metrics = compute_metrics(xgb_prob, y, wave, legit_edge_mask)
    hybrid_metrics = compute_metrics(hybrid_score, y, wave, legit_edge_mask)

    joblib.dump(xgb_model, XGB_MODEL_PATH)
    joblib.dump(iso_model, ISO_MODEL_PATH)

    feature_payload = {
        "features": FEATURES,
        "iso_min": iso_min,
        "iso_max": iso_max,
    }
    with FEATURES_PATH.open("w", encoding="utf-8") as features_file:
        json.dump(feature_payload, features_file, indent=2)
        features_file.write("\n")

    print(
        f"{'Model':<20}"
        f"{'PR-AUC (1-2)':>15}"
        f"{'Recall (1-2)':>15}"
        f"{'PR-AUC (3-4)':>15}"
        f"{'Recall (3-4)':>15}"
        f"{'Edge FPR (0)':>15}"
    )
    for label, metrics in (
        ("XGBoost-only", xgb_metrics),
        ("Hybrid (65/35)", hybrid_metrics),
    ):
        print(
            f"{label:<20}"
            f"{metrics['seen_pr_auc']:>15.4f}"
            f"{metrics['seen_recall']:>15.4f}"
            f"{metrics['unseen_pr_auc']:>15.4f}"
            f"{metrics['unseen_recall']:>15.4f}"
            f"{metrics['edge_fpr']:>15.4f}"
        )


if __name__ == "__main__":
    main()
