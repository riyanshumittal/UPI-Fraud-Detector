"""Generate a reproducible synthetic UPI transaction dataset."""

from __future__ import annotations

import csv
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 20261230

TOTAL_ROWS = 2000
N_NORMAL = 1080
N_FESTIVAL_EDGE = 60
N_NEW_PAYEE_EDGE = 60
N_LEGIT = N_NORMAL + N_FESTIVAL_EDGE + N_NEW_PAYEE_EDGE
N_FRAUD_PER_WAVE = 200

N_USERS = 320
N_PAYEES = 300

OUTPUT_FILE = Path(__file__).resolve().with_name("transactions.csv")

COLUMNS = [
    "user_id",
    "payee",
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
    "is_fraud",
    "wave",
]

NORMAL_HOUR_WEIGHTS = (
    1.0, 0.25, 0.15, 0.15, 0.25, 1.0,
    2.5, 4.0, 6.0, 7.0, 8.0, 8.0,
    8.0, 8.0, 8.0, 8.0, 7.5, 7.0,
    6.0, 5.0, 4.0, 3.0, 2.0, 1.5,
)

AMOUNT_LOG_MEAN = 7.2
AMOUNT_LOG_SIGMA = 0.85
NORMAL_AMOUNT_MIN = 25.0
NORMAL_AMOUNT_MAX = 6500.0


def sample_normal_amount(rng: random.Random) -> float:
    amount = rng.lognormvariate(AMOUNT_LOG_MEAN, AMOUNT_LOG_SIGMA)
    amount = min(NORMAL_AMOUNT_MAX, max(NORMAL_AMOUNT_MIN, amount))
    return round(amount, 2)


def normal_hour(rng: random.Random) -> int:
    return rng.choices(range(24), weights=NORMAL_HOUR_WEIGHTS, k=1)[0]


def generate_transactions() -> list[dict[str, Any]]:
    rng = random.Random(SEED)

    users = [f"U{i:04d}" for i in range(1, N_USERS + 1)]
    payees = [f"payee{i:04d}@upi" for i in range(1, N_PAYEES + 1)]

    known_payees: dict[str, tuple[str, ...]] = {}
    unknown_payees: dict[str, tuple[str, ...]] = {}
    for user_id in users:
        known = set(rng.sample(payees, rng.randint(3, 7)))
        known_payees[user_id] = tuple(sorted(known))
        unknown_payees[user_id] = tuple(p for p in payees if p not in known)

    core_normal_amounts = [sample_normal_amount(rng) for _ in range(N_NORMAL)]
    amount_mean = sum(core_normal_amounts) / len(core_normal_amounts)
    amount_std = math.sqrt(
        sum((amount - amount_mean) ** 2 for amount in core_normal_amounts)
        / len(core_normal_amounts)
    )

    def amount_zscore(amount: float) -> float:
        return round((amount - amount_mean) / amount_std, 2)

    records: list[dict[str, Any]] = []

    # Ordinary legitimate transactions.
    for index in range(N_NORMAL):
        user_id = rng.choice(users)
        amount = core_normal_amounts[index]
        records.append(
            {
                "user_id": user_id,
                "payee": rng.choice(known_payees[user_id]),
                "amount": amount,
                "hour": normal_hour(rng),
                "is_new_device": 0,
                "is_vpn": 0,
                "is_active_call": 0,
                "is_vpa_pasted": 0,
                "app_switches": rng.choices((0, 1, 2), weights=(72, 23, 5), k=1)[0],
                "pause_sec": rng.randint(8, 24),
                "txn_count_10m": rng.choices((1, 2, 3), weights=(78, 18, 4), k=1)[0],
                "amt_zscore": amount_zscore(amount),
                "is_new_payee": 0,
                "is_fraud": 0,
                "wave": 0,
            }
        )

    # Legitimate edge case: festival purchase with a trusted device.
    for _ in range(N_FESTIVAL_EDGE):
        user_id = rng.choice(users)
        amount = round(rng.uniform(15000.0, 42000.0), 2)
        records.append(
            {
                "user_id": user_id,
                "payee": rng.choice(known_payees[user_id]),
                "amount": amount,
                "hour": rng.randint(9, 21),
                "is_new_device": 0,
                "is_vpn": 0,
                "is_active_call": 0,
                "is_vpa_pasted": 0,
                "app_switches": rng.choices((0, 1), weights=(82, 18), k=1)[0],
                "pause_sec": rng.randint(10, 24),
                "txn_count_10m": rng.choices((1, 2, 3), weights=(76, 20, 4), k=1)[0],
                "amt_zscore": amount_zscore(amount),
                "is_new_payee": 0,
                "is_fraud": 0,
                "wave": 0,
            }
        )

    # Legitimate edge case: first payment to a new payee with normal behavior.
    for _ in range(N_NEW_PAYEE_EDGE):
        user_id = rng.choice(users)
        amount = sample_normal_amount(rng)
        records.append(
            {
                "user_id": user_id,
                "payee": rng.choice(unknown_payees[user_id]),
                "amount": amount,
                "hour": normal_hour(rng),
                "is_new_device": 0,
                "is_vpn": 0,
                "is_active_call": 0,
                "is_vpa_pasted": 0,
                "app_switches": rng.choices((0, 1, 2), weights=(76, 20, 4), k=1)[0],
                "pause_sec": rng.randint(9, 24),
                "txn_count_10m": rng.choices((1, 2), weights=(86, 14), k=1)[0],
                "amt_zscore": amount_zscore(amount),
                "is_new_payee": 1,
                "is_fraud": 0,
                "wave": 0,
            }
        )

    # Wave 1: velocity burst.
    for _ in range(N_FRAUD_PER_WAVE):
        user_id = rng.choice(users)
        amount = sample_normal_amount(rng)
        records.append(
            {
                "user_id": user_id,
                "payee": rng.choice(unknown_payees[user_id]),
                "amount": amount,
                "hour": normal_hour(rng),
                "is_new_device": int(rng.random() < 0.60),
                "is_vpn": int(rng.random() < 0.25),
                "is_active_call": int(rng.random() < 0.08),
                "is_vpa_pasted": int(rng.random() < 0.20),
                "app_switches": rng.randint(1, 4),
                "pause_sec": rng.randint(6, 22),
                "txn_count_10m": rng.randint(6, 12),
                "amt_zscore": amount_zscore(amount),
                "is_new_payee": 1,
                "is_fraud": 1,
                "wave": 1,
            }
        )

    # Wave 2: account takeover.
    for _ in range(N_FRAUD_PER_WAVE):
        user_id = rng.choice(users)
        target_zscore = rng.uniform(4.2, 6.0)
        amount = round(amount_mean + target_zscore * amount_std, 2)
        records.append(
            {
                "user_id": user_id,
                "payee": rng.choice(unknown_payees[user_id]),
                "amount": amount,
                "hour": rng.randint(1, 4),
                "is_new_device": 1,
                "is_vpn": 1,
                "is_active_call": int(rng.random() < 0.08),
                "is_vpa_pasted": int(rng.random() < 0.12),
                "app_switches": rng.randint(0, 2),
                "pause_sec": rng.randint(6, 22),
                "txn_count_10m": rng.randint(1, 4),
                "amt_zscore": amount_zscore(amount),
                "is_new_payee": 1,
                "is_fraud": 1,
                "wave": 2,
            }
        )

    # Wave 3: vishing / social engineering.
    for _ in range(N_FRAUD_PER_WAVE):
        user_id = rng.choice(users)
        target_zscore = rng.uniform(0.5, 3.2)
        amount = round(amount_mean + target_zscore * amount_std, 2)
        records.append(
            {
                "user_id": user_id,
                "payee": rng.choice(unknown_payees[user_id]),
                "amount": amount,
                "hour": normal_hour(rng),
                "is_new_device": 0,
                "is_vpn": 0,
                "is_active_call": 1,
                "is_vpa_pasted": 1,
                "app_switches": rng.randint(3, 7),
                "pause_sec": rng.randint(26, 95),
                "txn_count_10m": rng.choices((1, 2, 3), weights=(62, 28, 10), k=1)[0],
                "amt_zscore": amount_zscore(amount),
                "is_new_payee": 1,
                "is_fraud": 1,
                "wave": 3,
            }
        )

    # Wave 4: mule-ring structuring.
    for _ in range(N_FRAUD_PER_WAVE):
        user_id = rng.choice(users)
        amount = round(rng.uniform(4900.0, 4999.0), 2)
        records.append(
            {
                "user_id": user_id,
                "payee": rng.choice(unknown_payees[user_id]),
                "amount": amount,
                "hour": normal_hour(rng),
                "is_new_device": 0,
                "is_vpn": 0,
                "is_active_call": 0,
                "is_vpa_pasted": 0,
                "app_switches": rng.choices((0, 1, 2), weights=(70, 25, 5), k=1)[0],
                "pause_sec": rng.randint(8, 24),
                "txn_count_10m": rng.randint(4, 8),
                "amt_zscore": amount_zscore(amount),
                "is_new_payee": 1,
                "is_fraud": 1,
                "wave": 4,
            }
        )

    rng.shuffle(records)
    validate_records(records, amount_mean, amount_std)
    return records


def validate_records(
    records: list[dict[str, Any]], amount_mean: float, amount_std: float
) -> None:
    if len(records) != TOTAL_ROWS:
        raise ValueError(f"Expected {TOTAL_ROWS} records, got {len(records)}")

    expected_counts = {
        (0, 0): N_LEGIT,
        (1, 1): N_FRAUD_PER_WAVE,
        (2, 1): N_FRAUD_PER_WAVE,
        (3, 1): N_FRAUD_PER_WAVE,
        (4, 1): N_FRAUD_PER_WAVE,
    }
    wave_fraud_counts = Counter((row["wave"], row["is_fraud"]) for row in records)
    if dict(wave_fraud_counts) != expected_counts:
        raise ValueError(f"Unexpected wave/fraud counts: {wave_fraud_counts}")

    for row in records:
        if list(row.keys()) != COLUMNS:
            raise ValueError("Record columns do not match the required schema")

        wave = row["wave"]
        if row["is_fraud"] != (0 if wave == 0 else 1):
            raise ValueError("is_fraud does not match wave")

        if not 0 <= row["hour"] <= 23:
            raise ValueError("hour outside 0-23")
        if row["amount"] <= 0:
            raise ValueError("amount must be positive")
        if row["txn_count_10m"] < 1:
            raise ValueError("txn_count_10m must be positive")
        if row["pause_sec"] < 0 or row["app_switches"] < 0:
            raise ValueError("pause_sec and app_switches must be non-negative")

        for flag in ("is_new_device", "is_vpn", "is_active_call", "is_vpa_pasted", "is_new_payee"):
            if row[flag] not in (0, 1):
                raise ValueError(f"{flag} must be 0 or 1")

        expected_zscore = round(
            (row["amount"] - amount_mean) / amount_std, 2
        )
        if row["amt_zscore"] != expected_zscore:
            raise ValueError("amt_zscore does not match the amount")

        if wave == 0:
            if any(
                row[flag]
                for flag in ("is_new_device", "is_vpn", "is_active_call", "is_vpa_pasted")
            ):
                raise ValueError("Legitimate rows contain fraud-associated flags")

        elif wave == 1:
            if not (6 <= row["txn_count_10m"] <= 12) or row["is_new_payee"] != 1:
                raise ValueError("Invalid velocity-burst row")

        elif wave == 2:
            if row["is_new_device"] != 1 or row["is_vpn"] != 1:
                raise ValueError("Invalid account-takeover device/VPN flags")
            if not (1 <= row["hour"] <= 4) or row["amt_zscore"] <= 3.5:
                raise ValueError("Invalid account-takeover hour/z-score")

        elif wave == 3:
            if row["is_new_device"] != 0 or row["is_active_call"] != 1:
                raise ValueError("Invalid vishing device/call flags")
            if row["is_vpa_pasted"] != 1:
                raise ValueError("Invalid vishing VPA flag")
            if not (3 <= row["app_switches"] <= 7) or row["pause_sec"] <= 25:
                raise ValueError("Invalid vishing app-switch or pause behavior")

        elif wave == 4:
            if not (4900.0 <= row["amount"] <= 4999.0):
                raise ValueError("Structuring amount outside 4900-4999")
            if not (4 <= row["txn_count_10m"] <= 8):
                raise ValueError("Structuring transaction count outside 4-8")
            if row["is_new_payee"] != 1 or row["is_new_device"] != 0:
                raise ValueError("Invalid structuring payee/device flags")


def write_csv(records: list[dict[str, Any]]) -> None:
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=COLUMNS,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    records = generate_transactions()
    write_csv(records)


if __name__ == "__main__":
    main()
