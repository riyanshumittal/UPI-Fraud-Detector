"""FastAPI service for real-time UPI fraud scoring."""

from __future__ import annotations

import json
import random
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent

XGB_MODEL_PATH = BASE_DIR / "xgb_model.joblib"
ISO_MODEL_PATH = BASE_DIR / "iso_model.joblib"
FEATURES_PATH = BASE_DIR / "features.json"

VELOCITY_WINDOW_SECONDS = 10 * 60
HISTORY_LIMIT = 50
HISTORY_RETURN_LIMIT = 30

XGB_WEIGHT = 0.65
ISO_WEIGHT = 0.35

HARD_RULE_CALL_AND_PASTE = 75
HARD_RULE_NEW_DEVICE_VPN_AMOUNT = 85
HARD_RULE_STRUCTURING = 80
HARD_RULE_VELOCITY = 70

NORMAL_AMOUNT_MEAN = 1820.996861111111
NORMAL_AMOUNT_STD = 1532.1446679960002

SCENARIOS = ("legit", "traveler", "wave1", "wave2", "wave3", "wave4")

LEGIT_PAYEES = [
    "swiggy@okaxis",
    "zomato@okhdfcbank",
    "bigbasket@ybl",
    "jio@paytm",
    "irctc@upi",
    "cafe@okicici",
    "metro@okaxis",
    "kirana@ybl",
]

TRAVEL_PAYEES = [
    "indigo@okaxis",
    "hotelgrand@okicici",
    "irctc@ybl",
    "airportcab@paytm",
    "forex@okhdfcbank",
]

FRAUD_PAYEES = [
    "quickcash@ybl",
    "refund-help@okaxis",
    "kyc-update@paytm",
    "collect-now@okicici",
    "transfer-fast@upi",
    "pay-now@okhdfcbank",
    "refund-desk@ybl",
]

xgb_model: Any = None
iso_model: Any = None
features: list[str] = []
iso_min: float = 0.0
iso_max: float = 0.0
_artifacts_loaded = False

velocity_windows: dict[str, deque[float]] = defaultdict(deque)
history: list[dict[str, Any]] = []
latencies: list[float] = []
decision_counts: dict[str, int] = {"ALLOW": 0, "STEP_UP": 0, "BLOCK": 0}


class TransactionRequest(BaseModel):
    user_id: str
    payee: str
    amount: float
    hour: int
    is_new_device: int
    is_vpn: int
    is_active_call: int
    is_vpa_pasted: int
    app_switches: int
    pause_sec: float
    txn_count_10m: int
    amt_zscore: float
    is_new_payee: int
    wave: int | str


def load_artifacts() -> None:
    global xgb_model, iso_model, features, iso_min, iso_max, _artifacts_loaded

    if _artifacts_loaded:
        return

    with FEATURES_PATH.open("r", encoding="utf-8") as features_file:
        metadata = json.load(features_file)

    features = list(metadata["features"])
    iso_min = float(metadata["iso_min"])
    iso_max = float(metadata["iso_max"])
    xgb_model = joblib.load(XGB_MODEL_PATH)
    iso_model = joblib.load(ISO_MODEL_PATH)
    _artifacts_loaded = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(title="UPI Fraud Detection API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

load_artifacts()


def _update_velocity(user_id: str) -> int:
    now = time.time()
    window = velocity_windows[user_id]
    cutoff = now - VELOCITY_WINDOW_SECONDS
    while window and window[0] <= cutoff:
        window.popleft()
    window.append(now)
    return len(window)


def _decision_for_score(score: int) -> str:
    if score >= 80:
        return "BLOCK"
    if score >= 50:
        return "STEP_UP"
    return "ALLOW"


def _score_transaction(transaction: TransactionRequest) -> dict[str, Any]:
    started_at = time.perf_counter()

    window_count = _update_velocity(transaction.user_id)
    feature_values = {
        feature: getattr(transaction, feature) for feature in features
    }
    feature_values["txn_count_10m"] = max(
        int(transaction.txn_count_10m),
        window_count,
    )
    X = pd.DataFrame(
        [[feature_values[feature] for feature in features]],
        columns=features,
        dtype=float,
    )

    xgb_probabilities = xgb_model.predict_proba(X)[0]
    positive_index = int(np.flatnonzero(xgb_model.classes_ == 1)[0])
    xgb_prob = float(xgb_probabilities[positive_index])

    iso_raw = iso_model.score_samples(X)
    norm_iso = np.clip(
        (iso_max - iso_raw) / (iso_max - iso_min + 1e-9),
        0,
        1,
    )
    norm_iso_value = float(norm_iso[0])

    score = int(
        round(100 * (XGB_WEIGHT * xgb_prob + ISO_WEIGHT * norm_iso_value))
    )

    reasons: list[str] = []
    txn_count_10m = int(feature_values["txn_count_10m"])

    if transaction.is_active_call == 1 and transaction.is_vpa_pasted == 1:
        if score < HARD_RULE_CALL_AND_PASTE:
            score = HARD_RULE_CALL_AND_PASTE
        reasons.append("Active call + pasted VPA")

    if (
        transaction.is_new_device == 1
        and transaction.is_vpn == 1
        and transaction.amt_zscore > 3
    ):
        if score < HARD_RULE_NEW_DEVICE_VPN_AMOUNT:
            score = HARD_RULE_NEW_DEVICE_VPN_AMOUNT
        reasons.append("New device + VPN + high amount")

    if (
        4890 <= transaction.amount <= 5000
        and txn_count_10m >= 4
        and transaction.is_new_payee == 1
    ):
        if score < HARD_RULE_STRUCTURING:
            score = HARD_RULE_STRUCTURING
        reasons.append("Structuring / split payments")

    if transaction.is_new_payee == 1 and txn_count_10m >= 6:
        if score < HARD_RULE_VELOCITY:
            score = HARD_RULE_VELOCITY
        reasons.append("Velocity spike to new payee")

    score = max(0, min(100, int(score)))
    decision = _decision_for_score(score)
    latency_ms = round((time.perf_counter() - started_at) * 1000, 3)

    result = {
        "payee": str(transaction.payee),
        "amount": float(transaction.amount),
        "risk_score": int(score),
        "decision": decision,
        "reasons": reasons,
        "latency_ms": float(latency_ms),
        "wave": str(transaction.wave),
    }

    history.append(result)
    if len(history) > HISTORY_LIMIT:
        del history[:-HISTORY_LIMIT]

    latencies.append(latency_ms)
    decision_counts[decision] += 1
    return result


def _new_sim_user() -> str:
    return f"SIM-{uuid.uuid4().hex[:10].upper()}"


def _zscore(amount: float) -> float:
    return round((amount - NORMAL_AMOUNT_MEAN) / NORMAL_AMOUNT_STD, 2)


def _generate_legit() -> list[TransactionRequest]:
    payees = random.sample(LEGIT_PAYEES, k=5)
    transactions: list[TransactionRequest] = []

    for index in range(5):
        amount = round(random.uniform(150.0, 3000.0), 2)
        transactions.append(
            TransactionRequest(
                user_id=_new_sim_user(),
                payee=payees[index],
                amount=amount,
                hour=random.randint(8, 22),
                is_new_device=0,
                is_vpn=0,
                is_active_call=0,
                is_vpa_pasted=0,
                app_switches=random.choices((0, 1), weights=(75, 25))[0],
                pause_sec=random.randint(10, 23),
                txn_count_10m=random.choices((1, 2, 3), weights=(75, 20, 5))[0],
                amt_zscore=_zscore(amount),
                is_new_payee=0,
                wave="legit",
            )
        )

    return transactions


def _generate_traveler() -> list[TransactionRequest]:
    payees = random.sample(TRAVEL_PAYEES, k=5)
    transactions: list[TransactionRequest] = []

    for index in range(5):
        amount = round(random.uniform(1500.0, 4500.0), 2)
        transactions.append(
            TransactionRequest(
                user_id=_new_sim_user(),
                payee=payees[index],
                amount=amount,
                hour=random.choice((0, 1, 2, 3, 4, 22, 23)),
                is_new_device=0,
                is_vpn=1,
                is_active_call=0,
                is_vpa_pasted=0,
                app_switches=random.choices((0, 1), weights=(65, 35))[0],
                pause_sec=random.randint(10, 24),
                txn_count_10m=1,
                amt_zscore=_zscore(amount),
                is_new_payee=1,
                wave="traveler",
            )
        )

    return transactions


def _generate_wave1() -> list[TransactionRequest]:
    user_id = _new_sim_user()
    transactions: list[TransactionRequest] = []

    for index in range(5):
        amount = round(random.uniform(150.0, 4200.0), 2)
        transactions.append(
            TransactionRequest(
                user_id=user_id,
                payee=random.choice(FRAUD_PAYEES),
                amount=amount,
                hour=random.randint(9, 22),
                is_new_device=random.choices((0, 1), weights=(35, 65))[0],
                is_vpn=0,
                is_active_call=0,
                is_vpa_pasted=0,
                app_switches=random.randint(1, 3),
                pause_sec=random.randint(6, 18),
                txn_count_10m=6 + index,
                amt_zscore=_zscore(amount),
                is_new_payee=1,
                wave="wave1",
            )
        )

    return transactions


def _generate_wave2() -> list[TransactionRequest]:
    user_id = _new_sim_user()
    transactions: list[TransactionRequest] = []

    for _ in range(5):
        target_zscore = random.uniform(4.2, 6.0)
        amount = round(
            NORMAL_AMOUNT_MEAN + target_zscore * NORMAL_AMOUNT_STD,
            2,
        )
        transactions.append(
            TransactionRequest(
                user_id=user_id,
                payee=random.choice(FRAUD_PAYEES),
                amount=amount,
                hour=random.randint(1, 4),
                is_new_device=1,
                is_vpn=1,
                is_active_call=0,
                is_vpa_pasted=0,
                app_switches=random.randint(0, 2),
                pause_sec=random.randint(6, 20),
                txn_count_10m=random.randint(1, 3),
                amt_zscore=_zscore(amount),
                is_new_payee=1,
                wave="wave2",
            )
        )

    return transactions


def _generate_wave3() -> list[TransactionRequest]:
    user_id = _new_sim_user()
    transactions: list[TransactionRequest] = []

    for _ in range(5):
        amount = round(random.uniform(2500.0, 4700.0), 2)
        transactions.append(
            TransactionRequest(
                user_id=user_id,
                payee=random.choice(FRAUD_PAYEES),
                amount=amount,
                hour=random.randint(9, 21),
                is_new_device=0,
                is_vpn=0,
                is_active_call=1,
                is_vpa_pasted=1,
                app_switches=random.randint(3, 7),
                pause_sec=random.randint(30, 90),
                txn_count_10m=random.randint(1, 2),
                amt_zscore=_zscore(amount),
                is_new_payee=1,
                wave="wave3",
            )
        )

    return transactions


def _generate_wave4() -> list[TransactionRequest]:
    user_id = _new_sim_user()
    transactions: list[TransactionRequest] = []

    for index in range(5):
        amount = round(random.uniform(4900.0, 4999.0), 2)
        transactions.append(
            TransactionRequest(
                user_id=user_id,
                payee=random.choice(FRAUD_PAYEES),
                amount=amount,
                hour=random.randint(9, 21),
                is_new_device=0,
                is_vpn=0,
                is_active_call=0,
                is_vpa_pasted=0,
                app_switches=random.choices((0, 1, 2), weights=(65, 30, 5))[0],
                pause_sec=random.randint(8, 24),
                txn_count_10m=4 + index,
                amt_zscore=_zscore(amount),
                is_new_payee=1,
                wave="wave4",
            )
        )

    return transactions


SCENARIO_GENERATORS: dict[str, Callable[[], list[TransactionRequest]]] = {
    "legit": _generate_legit,
    "traveler": _generate_traveler,
    "wave1": _generate_wave1,
    "wave2": _generate_wave2,
    "wave3": _generate_wave3,
    "wave4": _generate_wave4,
}


@app.post("/score")
async def score_endpoint(transaction: TransactionRequest) -> dict[str, Any]:
    return _score_transaction(transaction)


@app.post("/simulate/{scenario}")
async def simulate_endpoint(scenario: str) -> list[dict[str, Any]]:
    generator = SCENARIO_GENERATORS.get(scenario)
    if generator is None:
        raise HTTPException(status_code=400, detail=f"Unknown scenario: {scenario}")

    transactions = generator()
    return [_score_transaction(transaction) for transaction in transactions]


@app.get("/history")
async def history_endpoint() -> list[dict[str, Any]]:
    return list(reversed(history[-HISTORY_RETURN_LIMIT:]))


@app.get("/metrics")
async def metrics_endpoint() -> dict[str, Any]:
    if latencies:
        p50, p95, p99 = (
            float(value)
            for value in np.percentile(latencies, [50, 95, 99])
        )
    else:
        p50 = p95 = p99 = 0.0

    return {
        "total": int(len(latencies)),
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "allow": int(decision_counts["ALLOW"]),
        "step_up": int(decision_counts["STEP_UP"]),
        "block": int(decision_counts["BLOCK"]),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)
