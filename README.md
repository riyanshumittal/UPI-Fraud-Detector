#  UPI Fraud Detector — Real-Time Risk Engine
**Built by Team Logic Node**

A real-time, pre-transaction UPI fraud detection engine that sits between a user tapping **Proceed to Pay** and funds leaving the bank account. Instead of relying on naive keyword blacklists (which break legitimate merchant refunds like `flipkart.refund@okaxis`) or flat global amount blocks, it combines **Payee Reputation & Graph Intelligence**, **Hybrid Machine Learning (`XGBoost` + `IsolationForest`)**, and **Silent Behavioral Telemetry** to return an instant **`ALLOW`**, **`STEP_UP`**, or **`BLOCK`** decision in milliseconds.

---

##  Key Architectural Highlights

1. **Zero Keyword Blocking (No False Positives)**
   - Never flags UPI IDs based on words in the handle (e.g., `refund`, `cashback`, `kyc`).
   - Enforces only strict **VPA syntax & NPCI handle validation** (`@oksbi`, `@okaxis`, `@okhdfcbank`, `@okicici`, `@ybl`, `@paytm`, `@upi`, etc.).

2. **Payee Reputation & Graph Intelligence Layer**
   - **Account Age:** Identifies newly created, unverified personal accounts (`<= 7 days` old).
   - **Live Fan-In Velocity:** Tracks unique senders paying the same VPA over a rolling 60-minute window to detect classic mule-account spikes.
   - **Verified Merchant Registry:** Exempts KYC-verified merchants (hospitals, airlines, e-commerce platforms) from false-positive high-value friction.
   - **1930 / I4C Cybercrime Feed:** Blocks VPAs with reported fraud complaints immediately—even for low-value transactions.
   *(Note: In this prototype, `PAYEE_REGISTRY` simulates bank KYC and 1930/I4C APIs; in production, it plugs directly into live NPCI/PSP feeds.)*

3. **Hybrid ML Risk Scoring (`XGBoost` 65% + `IsolationForest` 35%)**
   - Evaluates **11 real-time features**:
     - *Transaction Context:* `amount`, `amt_zscore`, `hour`, `is_new_payee`
     - *Behavioral Signals:* `is_active_call`, `is_vpa_pasted`, `app_switches`, `pause_sec`
     - *Device & Velocity:* `is_new_device`, `is_vpn`, `txn_count_10m`

4. **Authentic Mobile Checkout Simulator (`pay_demo.html`)**
   - Sleek **9:19.5 iPhone Pro Max** viewport that scales cleanly on laptop screens.
   - Zero fake demo checkboxes or autofill buttons.
   - Authentic **NPCI-style 4-digit UPI PIN keypad** before every scoring request.
   - **Silent background telemetry** using browser events (`onpaste`, `visibilitychange`, and screen pause timer).

---

##  Decision Thresholds

| Score Range | Decision | Action |
| :--- | :--- | :--- |
| `0 – 49` | **`ALLOW`** | Payment proceeds with zero friction |
| `50 – 79` | **`STEP_UP`** | Triggers extra verification / user confirmation |
| `80 – 100` | **`BLOCK`** | Transaction stopped before funds leave the account |

---

##  Tech Stack

- **Backend API:** Python, FastAPI, Uvicorn, Pydantic
- **Machine Learning:** `XGBoost`, `Scikit-Learn` (`IsolationForest`), `NumPy`, `Pandas`, `Joblib`
- **Frontend Checkout Simulator:** HTML5, Tailwind CSS, Vanilla JavaScript
- **Monitoring Dashboard:** React (Vite)

---

##  Project Structure

```text
UPI-Fraud-Detector/
├── main.py                # FastAPI server, Payee Intelligence, Fan-In tracker & ML scoring
├── xgb_model.joblib       # Trained XGBoost classifier
├── iso_model.joblib       # Trained IsolationForest anomaly detector
├── features.json          # Feature schema & IsolationForest normalization bounds
├── pay_demo.html          # PhonePe/GPay-style iPhone checkout simulator + UPI PIN keypad
└── README.md              # Project documentation
```

---

##  Getting Started

### 1. Run the FastAPI Backend
```bash
pip install fastapi uvicorn pydantic joblib numpy pandas scikit-learn xgboost
python -m uvicorn main:app --reload --port 8000
```
Once running, you should see:
```text
INFO: Application startup complete.
```

### 2. Launch the Mobile Checkout Simulator
Open **`pay_demo.html`** directly in your browser (double-click or use VS Code Live Server).

---

##  API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/score` | Scores a live UPI transaction and returns `risk_score`, `decision`, `reasons`, `latency_ms`, and `payee_intel` |
| `GET` | `/payee/{payee}` | Inspect a UPI ID's live reputation profile (account age, KYC status, 1930 reports, fan-in count) |
| `POST` | `/simulate/{scenario}` | Runs batch simulations (`legit`, `traveler`, `wave1`, `wave2`, `wave3`, `wave4`) |
| `GET` | `/history` | Returns the latest 30 scored transactions |
| `GET` | `/metrics` | Returns latency percentiles (`p50`, `p95`, `p99`) and `ALLOW`/`STEP_UP`/`BLOCK` counts |

---

##  Demo Test Cases (Simulated Registry)

| UPI ID | Amount | Expected Decision | Why |
| :--- | :--- | :--- | :--- |
| `apollohospital@okhdfcbank` | `₹70,000` | **`ALLOW`** | Verified merchant, 2,100 days old, 0 reports (high amount alone is never blocked) |
| `flipkart.refund@okaxis` | `₹2,500` | **`ALLOW`** | Verified merchant (zero keyword blocking on `refund`) |
| `amit.mule@ybl` | `₹2,000` | **`BLOCK`** | 2-day-old account + 42+ unique senders in 1h (classic mule fan-in spike) |
| `rohit.k@okicici` | `₹500` | **`BLOCK`** | Reported 7 times on 1930 / I4C cybercrime portal |

---

##  Future Scope

- **Live PSP & NPCI Integration:** Connect `PAYEE_REGISTRY` directly to real bank KYC databases and NPCI handle lookup APIs.
- **Native Mobile SDK (Android / iOS):** Capture OS-level active call status, screen-sharing detection, and VPN state silently.
- **Graph Database (Neo4j):** Detect multi-hop mule networks and circular money laundering rings in real time.

---

**Team Logic Node** — *Think • Build • Innovate*
