import React, { useCallback, useEffect, useMemo, useState } from "react";

const API_BASE = "http://localhost:8000";
const LATENCY_TARGET_MS = 20000;
const REFRESH_INTERVAL_MS = 5000;

const SCENARIOS = [
  {
    id: "legit",
    label: "Legit",
    dotClass: "bg-emerald-500",
    description: "Run 5 normal legitimate transactions",
  },
  {
    id: "traveler",
    label: "Traveler",
    dotClass: "bg-sky-500",
    description: "Run 5 legitimate traveler transactions",
  },
  {
    id: "wave1",
    label: "Wave 1",
    dotClass: "bg-indigo-500",
    description: "Run 5 velocity-burst transactions",
  },
  {
    id: "wave2",
    label: "Wave 2",
    dotClass: "bg-violet-500",
    description: "Run 5 account-takeover transactions",
  },
  {
    id: "wave3",
    label: "Wave 3",
    dotClass: "bg-amber-500",
    description: "Run 5 vishing / social-engineering transactions",
  },
  {
    id: "wave4",
    label: "Wave 4",
    dotClass: "bg-red-500",
    description: "Run 5 mule-ring structuring transactions",
  },
];

const WAVE_ROWS = [
  { id: "wave1", label: "Wave 1", name: "Velocity burst" },
  { id: "wave2", label: "Wave 2", name: "Account takeover" },
  { id: "wave3", label: "Wave 3", name: "Vishing / social engineering" },
  { id: "wave4", label: "Wave 4", name: "Mule-ring structuring" },
];

const STATIC_RULES_BASELINE = {
  wave1: 45,
  wave2: 60,
  wave3: 30,
  wave4: 50,
};

const DECISION_STYLES = {
  ALLOW: {
    badge: "bg-green-50 text-green-700 ring-green-600/20",
    dot: "bg-green-500",
  },
  STEP_UP: {
    badge: "bg-amber-50 text-amber-800 ring-amber-600/20",
    dot: "bg-amber-500",
  },
  BLOCK: {
    badge: "bg-red-50 text-red-700 ring-red-600/20",
    dot: "bg-red-500",
  },
};

const FALLBACK_DECISION_STYLE = {
  badge: "bg-slate-100 text-slate-700 ring-slate-200",
  dot: "bg-slate-400",
};

const ICON_PATHS = {
  total: ["M4 6h16", "M4 12h16", "M4 18h10"],
  latency: ["M12 7v5l3 2"],
  shield: ["M12 3l7 4v5c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V7l7-4z"],
  bell: [
    "M15 17h5l-1.4-2.1A2 2 0 0 1 18 13.8V10a6 6 0 0 0-12 0v3.8c0 .4-.1.8-.3 1.1L4 17h5",
    "M10 20a2.5 2.5 0 0 0 4 0",
  ],
  refresh: ["M20 11a8 8 0 1 0-2.3 5.7", "M20 4v7h-7"],
  brand: [
    "M12 3l7 4v5c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V7l7-4z",
    "M9 12l2 2 4-4",
  ],
};

const integerFormatter = new Intl.NumberFormat("en-IN");
const currencyFormatter = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

function formatInteger(value) {
  const number = Number(value);
  return Number.isFinite(number) ? integerFormatter.format(number) : "—";
}

function formatCurrency(value) {
  const number = Number(value);
  return Number.isFinite(number) ? currencyFormatter.format(number) : "—";
}

function normalizeWave(value) {
  const normalized = String(value ?? "")
    .trim()
    .toLowerCase()
    .replace(/[\s_-]+/g, "");
  const match = normalized.match(/^(?:wave|w)?([1-4])$/);
  return match ? `wave${match[1]}` : null;
}

function isDetected(item) {
  const decision = String(item?.decision ?? "").toUpperCase();
  return decision === "STEP_UP" || decision === "BLOCK";
}

function describeError(error) {
  if (error instanceof TypeError) {
    return `Cannot reach the scoring API at ${API_BASE}. Check that the FastAPI server is running.`;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return "An unexpected API error occurred.";
}

function Icon({ name, className = "h-4 w-4" }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      {name === "latency" ? <circle cx="12" cy="12" r="9" /> : null}
      {(ICON_PATHS[name] ?? []).map((path) => (
        <path key={path} d={path} />
      ))}
    </svg>
  );
}

function KpiCard({ label, value, icon, iconClass, children }) {
  return (
    <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <p className="text-sm font-medium text-slate-500">{label}</p>
        <span
          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${iconClass}`}
        >
          <Icon name={icon} className="h-5 w-5" />
        </span>
      </div>
      <p className="mt-2 text-3xl font-semibold tracking-tight text-slate-900 tabular-nums">
        {value}
      </p>
      <div className="mt-3 text-xs leading-5 text-slate-500">{children}</div>
    </article>
  );
}

function CoverageChart({ rows }) {
  return (
    <section
      aria-labelledby="coverage-heading"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <h2
            id="coverage-heading"
            className="text-base font-semibold text-slate-900"
          >
            Detection Coverage by Wave
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            Static-rule baseline compared with live hybrid-engine flags from
            the current decision history.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-slate-600">
          <span className="inline-flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-full bg-slate-400" />
            Static Rules
            <span className="text-slate-400">(illustrative)</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-full bg-indigo-600" />
            Hybrid Engine
            <span className="text-slate-400">(live)</span>
          </span>
        </div>
      </div>

      <div className="mt-6 space-y-5">
        {rows.map((row) => (
          <div
            key={row.id}
            className="grid grid-cols-1 gap-3 sm:grid-cols-[9.5rem_minmax(0,1fr)_5.5rem] sm:items-center sm:gap-4"
          >
            <div>
              <p className="text-sm font-semibold text-slate-900">
                {row.label}
              </p>
              <p className="text-xs text-slate-500">{row.name}</p>
            </div>

            <div className="space-y-2">
              <div className="flex items-center gap-2.5">
                <span className="w-14 shrink-0 text-[10px] font-semibold uppercase tracking-[0.08em] text-slate-400">
                  Static
                </span>
                <div
                  className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-100"
                  aria-hidden="true"
                >
                  <div
                    className="h-full rounded-full bg-slate-400"
                    style={{ width: `${row.staticValue}%` }}
                  />
                </div>
                <span className="w-10 shrink-0 text-right text-xs font-semibold tabular-nums text-slate-600">
                  {row.staticValue}%
                </span>
              </div>

              <div className="flex items-center gap-2.5">
                <span className="w-14 shrink-0 text-[10px] font-semibold uppercase tracking-[0.08em] text-indigo-500">
                  Hybrid
                </span>
                <div
                  className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-100"
                  aria-hidden="true"
                >
                  {row.liveValue !== null ? (
                    <div
                      className="h-full rounded-full bg-indigo-600 transition-all duration-500"
                      style={{ width: `${row.liveValue}%` }}
                    />
                  ) : null}
                </div>
                <span
                  className={`w-10 shrink-0 text-right text-xs font-semibold tabular-nums ${
                    row.liveValue === null
                      ? "text-slate-400"
                      : "text-indigo-700"
                  }`}
                >
                  {row.liveValue === null ? "—" : `${row.liveValue}%`}
                </span>
              </div>
            </div>

            <div className="hidden text-right text-[11px] leading-4 text-slate-500 sm:block">
              {row.samples > 0 ? (
                <>
                  <span className="block font-semibold text-slate-700">
                    {row.detected}/{row.samples} flagged
                  </span>
                  <span className="block">live history</span>
                </>
              ) : (
                <span className="block text-slate-400">no live data</span>
              )}
            </div>
          </div>
        ))}
      </div>

      <p className="mt-5 border-t border-slate-100 pt-4 text-xs text-slate-500">
        Static Rules bars are an illustrative baseline. Hybrid Engine bars show
        the share of matching wave transactions in the current feed flagged as
        STEP_UP or BLOCK.
      </p>
    </section>
  );
}

function DecisionFeed({ items, loading }) {
  const hasItems = items.length > 0;

  return (
    <section
      aria-labelledby="feed-heading"
      className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm"
    >
      <div className="flex flex-col gap-2 border-b border-slate-100 px-5 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div>
          <h2
            id="feed-heading"
            className="text-base font-semibold text-slate-900"
          >
            Live Decision Feed
          </h2>
          <p className="mt-0.5 text-sm text-slate-500">
            Newest scored transactions first · last 30 shown
          </p>
        </div>
        <div className="inline-flex items-center gap-2 self-start rounded-full bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600 ring-1 ring-inset ring-slate-200 sm:self-auto">
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              loading ? "animate-pulse bg-amber-400" : "bg-emerald-500"
            }`}
          />
          {loading && !hasItems
            ? "Syncing feed"
            : `${items.length} ${items.length === 1 ? "decision" : "decisions"} in view`}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[980px] text-left text-sm">
          <thead>
            <tr className="border-b border-slate-100 bg-slate-50/70 text-[11px] font-semibold uppercase tracking-[0.08em] text-slate-500">
              <th scope="col" className="px-5 py-3 sm:px-6">
                Payee
              </th>
              <th scope="col" className="px-4 py-3 text-right">
                Amount
              </th>
              <th scope="col" className="px-4 py-3 text-right">
                Risk
              </th>
              <th scope="col" className="px-4 py-3">
                Decision
              </th>
              <th scope="col" className="px-4 py-3">
                Wave
              </th>
              <th scope="col" className="px-4 py-3">
                Reasons
              </th>
              <th scope="col" className="px-5 py-3 text-right sm:px-6">
                Latency
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {!hasItems ? (
              <tr>
                <td colSpan={7} className="px-6 py-14 text-center">
                  <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-full bg-slate-100 text-slate-400">
                    <Icon name="total" className="h-5 w-5" />
                  </div>
                  <p className="mt-3 text-sm font-semibold text-slate-900">
                    {loading ? "Loading live decisions…" : "No decisions yet"}
                  </p>
                  <p className="mx-auto mt-1 max-w-sm text-sm text-slate-500">
                    {loading
                      ? "Syncing with the scoring API."
                      : "Run a scenario above to populate the feed with scored transactions."}
                  </p>
                </td>
              </tr>
            ) : (
              items.map((item, index) => {
                const decisionStyle =
                  DECISION_STYLES[item.decision] ?? FALLBACK_DECISION_STYLE;
                const reasons = Array.isArray(item.reasons)
                  ? item.reasons
                  : [];
                const riskScore = Number(item.risk_score);
                const latency = Number(item.latency_ms);
                const payee = String(item.payee ?? "");

                return (
                  <tr
                    key={`${payee}-${item.wave}-${index}`}
                    className="transition-colors hover:bg-slate-50/80"
                  >
                    <td className="whitespace-nowrap px-5 py-3.5 sm:px-6">
                      <span
                        className="block max-w-[180px] truncate font-medium text-slate-900"
                        title={payee}
                      >
                        {payee || "—"}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5 text-right font-medium tabular-nums text-slate-800">
                      {formatCurrency(item.amount)}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5 text-right">
                      <span className="font-semibold tabular-nums text-slate-900">
                        {Number.isFinite(riskScore) ? riskScore : "—"}
                      </span>
                      <span className="text-xs text-slate-400"> / 100</span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold ring-1 ring-inset ${decisionStyle.badge}`}
                      >
                        <span
                          className={`h-1.5 w-1.5 rounded-full ${decisionStyle.dot}`}
                        />
                        {item.decision}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5">
                      <span className="inline-flex items-center rounded-md bg-slate-100 px-2 py-1 font-mono text-[11px] font-medium text-slate-600">
                        {item.wave}
                      </span>
                    </td>
                    <td className="px-4 py-3.5">
                      {reasons.length > 0 ? (
                        <div className="flex max-w-[360px] flex-wrap gap-1.5">
                          {reasons.map((reason, reasonIndex) => (
                            <span
                              key={`${reason}-${reasonIndex}`}
                              className="inline-flex items-center rounded-md bg-slate-100 px-2 py-1 text-[11px] font-medium leading-none text-slate-700 ring-1 ring-inset ring-slate-200"
                            >
                              {reason}
                            </span>
                          ))}
                        </div>
                      ) : (
                        <span className="text-slate-400">—</span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-5 py-3.5 text-right text-xs font-medium tabular-nums text-slate-600 sm:px-6">
                      {Number.isFinite(latency)
                        ? `${latency.toFixed(1)} ms`
                        : "—"}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function App() {
  const [metrics, setMetrics] = useState(null);
  const [history, setHistory] = useState([]);
  const [busyScenario, setBusyScenario] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [initialLoading, setInitialLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);

  const loadDashboard = useCallback(async ({ quiet = false } = {}) => {
    if (!quiet) {
      setRefreshing(true);
    }

    try {
      const [metricsResponse, historyResponse] = await Promise.all([
        fetch(`${API_BASE}/metrics`, {
          headers: { Accept: "application/json" },
        }),
        fetch(`${API_BASE}/history`, {
          headers: { Accept: "application/json" },
        }),
      ]);

      if (!metricsResponse.ok) {
        throw new Error(
          `Metrics request failed with status ${metricsResponse.status}.`
        );
      }
      if (!historyResponse.ok) {
        throw new Error(
          `History request failed with status ${historyResponse.status}.`
        );
      }

      const [metricsData, historyData] = await Promise.all([
        metricsResponse.json(),
        historyResponse.json(),
      ]);

      setMetrics(metricsData);
      setHistory(Array.isArray(historyData) ? historyData : []);
      setLastUpdated(new Date());
      setError("");
    } catch (requestError) {
      setError(describeError(requestError));
    } finally {
      if (!quiet) {
        setRefreshing(false);
      }
      setInitialLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
    const intervalId = window.setInterval(() => {
      loadDashboard({ quiet: true });
    }, REFRESH_INTERVAL_MS);

    return () => window.clearInterval(intervalId);
  }, [loadDashboard]);

  const runScenario = async (scenario) => {
    if (busyScenario) {
      return;
    }

    setBusyScenario(scenario.id);
    setError("");

    try {
      const response = await fetch(`${API_BASE}/simulate/${scenario.id}`, {
        method: "POST",
        headers: { Accept: "application/json" },
      });

      if (!response.ok) {
        throw new Error(
          `Simulation for ${scenario.id} failed with status ${response.status}.`
        );
      }

      await response.json();
      await loadDashboard({ quiet: true });
    } catch (requestError) {
      setError(describeError(requestError));
    } finally {
      setBusyScenario(null);
    }
  };

  const hasMetrics = metrics !== null;
  const total = Number(metrics?.total) || 0;
  const p50 = Number(metrics?.p50) || 0;
  const p95 = Number(metrics?.p95) || 0;
  const p99 = Number(metrics?.p99) || 0;
  const allow = Number(metrics?.allow) || 0;
  const stepUp = Number(metrics?.step_up) || 0;
  const block = Number(metrics?.block) || 0;

  const blockRate = total > 0 ? (block / total) * 100 : 0;
  const stepUpRate = total > 0 ? (stepUp / total) * 100 : 0;
  const p99OnTarget = p99 <= LATENCY_TARGET_MS;
  const p99Percent = Math.min(
    100,
    Math.max(0, (p99 / LATENCY_TARGET_MS) * 100)
  );

  const chartRows = useMemo(
    () =>
      WAVE_ROWS.map((row) => {
        const waveItems = history.filter(
          (item) => normalizeWave(item?.wave) === row.id
        );
        const detected = waveItems.filter(isDetected).length;

        return {
          ...row,
          staticValue: STATIC_RULES_BASELINE[row.id],
          liveValue:
            waveItems.length > 0
              ? Math.round((detected / waveItems.length) * 100)
              : null,
          samples: waveItems.length,
          detected,
        };
      }),
    [history]
  );

  const statusLabel = error
    ? "API offline"
    : initialLoading
      ? "Connecting"
      : "Live";
  const statusDotClass = error
    ? "bg-red-500"
    : initialLoading
      ? "bg-amber-400"
      : "bg-emerald-500";
  const updatedLabel = lastUpdated
    ? lastUpdated.toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      })
    : null;

  return (
    <div className="min-h-screen bg-[#f6f9fc] text-slate-900 antialiased">
      <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 sm:py-8 lg:px-8">
        <header className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="flex items-center gap-3.5">
            <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-indigo-600 text-white shadow-sm">
              <Icon name="brand" className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
                UPI Fraud Console
              </h1>
              <p className="mt-0.5 text-sm text-slate-500">
                Real-time hybrid risk scoring, scenario simulation and decision
                monitoring
              </p>
            </div>
          </div>

          <div className="flex items-center justify-between gap-3 md:justify-end">
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <span
                className={`h-2 w-2 rounded-full ${statusDotClass} ${
                  !error && !initialLoading ? "animate-pulse" : ""
                }`}
              />
              <span className="font-semibold text-slate-600">
                {statusLabel}
              </span>
              {updatedLabel ? (
                <span className="hidden text-slate-400 sm:inline">
                  · {updatedLabel}
                </span>
              ) : null}
            </div>

            <button
              type="button"
              onClick={() => loadDashboard()}
              disabled={refreshing}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm font-semibold text-slate-700 shadow-sm transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
            >
              <Icon
                name="refresh"
                className={`h-4 w-4 ${refreshing ? "animate-spin" : ""}`}
              />
              <span>{refreshing ? "Refreshing" : "Refresh"}</span>
            </button>
          </div>
        </header>

        <main className="mt-6 space-y-6">
          {error ? (
            <div
              role="alert"
              className="flex flex-col gap-3 rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="flex items-start gap-2.5">
                <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-red-100 text-xs font-bold text-red-600">
                  !
                </span>
                <p>
                  <span className="font-semibold">API error:</span> {error}
                </p>
              </div>
              <button
                type="button"
                onClick={() => loadDashboard()}
                className="self-start rounded-lg border border-red-200 bg-white px-3 py-1.5 text-xs font-semibold text-red-700 transition hover:bg-red-100 sm:self-auto"
              >
                Retry
              </button>
            </div>
          ) : null}

          <section
            aria-label="Key performance indicators"
            className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4"
          >
            <KpiCard
              label="Total Scored"
              value={hasMetrics ? formatInteger(total) : "—"}
              icon="total"
              iconClass="bg-indigo-50 text-indigo-600"
            >
              {hasMetrics ? (
                <>
                  <span className="font-semibold text-slate-700">
                    {formatInteger(allow)}
                  </span>{" "}
                  allowed ·{" "}
                  <span className="font-semibold text-slate-700">
                    {formatInteger(block)}
                  </span>{" "}
                  blocked
                </>
              ) : (
                "Waiting for metrics"
              )}
            </KpiCard>

            <KpiCard
              label="p99 Latency"
              value={
                hasMetrics ? (
                  <>
                    {p99.toFixed(1)}
                    <span className="ml-1 text-base font-medium text-slate-400">
                      ms
                    </span>
                  </>
                ) : (
                  "—"
                )
              }
              icon="latency"
              iconClass="bg-violet-50 text-violet-600"
            >
              {hasMetrics ? (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                        p99OnTarget
                          ? "bg-emerald-50 text-emerald-700"
                          : "bg-red-50 text-red-700"
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          p99OnTarget ? "bg-emerald-500" : "bg-red-500"
                        }`}
                      />
                      {p99OnTarget ? "On target" : "Over target"}
                    </span>
                    <span className="text-slate-500">
                      Target ≤ {formatInteger(LATENCY_TARGET_MS)} ms
                    </span>
                  </div>
                  <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-100">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        p99OnTarget ? "bg-emerald-500" : "bg-red-500"
                      }`}
                      style={{
                        width: `${p99Percent}%`,
                        minWidth:
                          p99 > 0 && p99Percent > 0 ? "4px" : undefined,
                      }}
                    />
                  </div>
                  <p className="mt-2">
                    p50 {p50.toFixed(1)} ms · p95 {p95.toFixed(1)} ms
                  </p>
                </>
              ) : (
                "Waiting for metrics"
              )}
            </KpiCard>

            <KpiCard
              label="Hard Block Rate"
              value={
                hasMetrics ? (
                  <>
                    {blockRate.toFixed(1)}
                    <span className="ml-0.5 text-base font-medium text-slate-400">
                      %
                    </span>
                  </>
                ) : (
                  "—"
                )
              }
              icon="shield"
              iconClass="bg-red-50 text-red-600"
            >
              {hasMetrics ? (
                <>
                  <span className="font-semibold text-slate-700">
                    {formatInteger(block)}
                  </span>{" "}
                  blocked out of {formatInteger(total)} scored
                </>
              ) : (
                "Waiting for metrics"
              )}
            </KpiCard>

            <KpiCard
              label="Step-Up Alerts"
              value={hasMetrics ? formatInteger(stepUp) : "—"}
              icon="bell"
              iconClass="bg-amber-50 text-amber-600"
            >
              {hasMetrics ? (
                <>
                  <span className="font-semibold text-slate-700">
                    {stepUpRate.toFixed(1)}%
                  </span>{" "}
                  of scored transactions sent to review
                </>
              ) : (
                "Waiting for metrics"
              )}
            </KpiCard>
          </section>

          <section
            aria-labelledby="simulator-heading"
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
          >
            <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <h2
                  id="simulator-heading"
                  className="text-base font-semibold text-slate-900"
                >
                  Scenario Simulator
                </h2>
                <p className="mt-0.5 text-sm text-slate-500">
                  Trigger a five-transaction scenario, then refresh the feed and
                  metrics.
                </p>
              </div>
              <span
                className="text-xs font-medium text-slate-400"
                aria-live="polite"
              >
                {busyScenario
                  ? `Running ${busyScenario}…`
                  : "5 transactions per run"}
              </span>
            </div>

            <div className="mt-4 flex flex-wrap gap-2.5">
              {SCENARIOS.map((scenario) => {
                const isRunning = busyScenario === scenario.id;
                const isDisabled = busyScenario !== null;
                const isDimmed = isDisabled && !isRunning;

                return (
                  <button
                    key={scenario.id}
                    type="button"
                    onClick={() => runScenario(scenario)}
                    disabled={isDisabled}
                    aria-label={`Run ${scenario.label} (${scenario.id}) scenario`}
                    title={scenario.description}
                    className={`inline-flex items-center justify-center gap-2 rounded-xl border px-3.5 py-2.5 text-sm font-semibold transition duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 ${
                      isRunning
                        ? "border-indigo-600 bg-indigo-600 text-white shadow-sm"
                        : "border-slate-200 bg-white text-slate-700 hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
                    } ${isDimmed ? "cursor-not-allowed opacity-50" : ""}`}
                  >
                    {isRunning ? (
                      <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/40 border-t-white" />
                    ) : (
                      <span
                        className={`h-2 w-2 rounded-full ${scenario.dotClass}`}
                      />
                    )}
                    <span>
                      {isRunning
                        ? `Running ${scenario.label}…`
                        : scenario.label}
                    </span>
                  </button>
                );
              })}
            </div>
          </section>

          <CoverageChart rows={chartRows} />

          <DecisionFeed items={history} loading={initialLoading} />
        </main>
      </div>
    </div>
  );
}
