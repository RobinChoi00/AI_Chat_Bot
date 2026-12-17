import Link from "next/link";
import { historyDetailHref } from "@/lib/adminHistory";
import { getBackendUrl } from "@/lib/backendUrl";

const BACKEND = getBackendUrl();
const ALLOWED_DAYS = [7, 14, 30] as const;
export const dynamic = "force-dynamic";

export type RouteCheckSummary = {
  days: number;
  checked: number;
  failed: number;
  agreed: number;
  disagreed: number;
  disagreed_high_confidence: number;
  by_route: Record<string, number>;
  disagreement_pairs: Record<string, number>;
  recent_disagreements: {
    created_at: string | null;
    session_id: string;
    session_record_id: number | null;
    routed_intent: string;
    model_label: string | null;
    handoff: boolean;
    customer_message: string | null;
  }[];
};

async function fetchChecks(days: number) {
  const key = process.env.ADMIN_API_KEY;
  if (!key) return { data: null, error: "ADMIN_API_KEY is not configured." };
  try {
    const response = await fetch(`${BACKEND}/admin/sales/route-checks?days=${days}`, {
      headers: { "X-Admin-Key": key },
      cache: "no-store",
      signal: AbortSignal.timeout(15_000),
    });
    if (response.status === 401 || response.status === 403) {
      return { data: null, error: "Admin access was rejected by the backend. Check the server admin key." };
    }
    if (response.status === 404) {
      return { data: null, error: "The backend must be updated before routing checks are available." };
    }
    if (!response.ok) return { data: null, error: `Backend returned ${response.status}` };
    return { data: (await response.json()) as RouteCheckSummary, error: null };
  } catch {
    return { data: null, error: "Routing checks could not be loaded. Check the backend connection and try again." };
  }
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-xl border border-gray-200 bg-white px-4 py-3">
      <div className="text-xs text-gray-500">{label}</div>
      <div className="text-xl font-semibold text-gray-900">{value}</div>
    </div>
  );
}

export default async function AdminSalesRoutingPage({
  searchParams,
}: {
  searchParams: Promise<{ days?: string }>;
}) {
  const { days: rawDays } = await searchParams;
  const days = ALLOWED_DAYS.find((value) => String(value) === rawDays) ?? 14;
  const { data, error } = await fetchChecks(days);
  const answered = data ? data.agreed + data.disagreed : 0;
  const agreement = answered ? `${Math.round((data!.agreed / answered) * 100)}%` : "—";

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="border-b border-gray-200 bg-white px-6 py-4">
        <div className="mx-auto max-w-7xl">
          <h1 className="text-lg font-semibold text-gray-900">Sales routing check</h1>
          <p className="text-xs text-gray-500">
            Shadow mode: when the rules send a turn toward Warranty, parts, an order change or a person, the router
            model labels the same turn. Customers see no change.
          </p>
          <Link href="/admin/sales" className="mt-2 inline-block text-sm text-indigo-700 underline">
            ← Sales AI dashboard
          </Link>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-6 py-6">
        <div className="mb-4 flex flex-wrap items-center gap-2">
          <span className="text-sm text-gray-600">Time window:</span>
          {ALLOWED_DAYS.map((n) => (
            <Link
              key={n}
              href={`/admin/sales/routing?days=${n}`}
              aria-current={n === days ? "page" : undefined}
              className={`rounded-full px-3 py-1 text-xs font-medium ${
                n === days ? "bg-brand-600 text-white" : "border border-gray-300 bg-white text-gray-700 hover:bg-gray-100"
              }`}
            >
              Last {n} days
            </Link>
          ))}
        </div>
        {error ? (
          <div className="mb-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">{error}</div>
        ) : null}
        {data ? (
          <>
            <div className="mb-6 grid grid-cols-2 gap-3 md:grid-cols-5">
              <Stat label="Turns checked" value={data.checked} />
              <Stat label="Agreement" value={agreement} />
              <Stat label="Disagreed" value={data.disagreed} />
              <Stat label="Disagreed (model sure)" value={data.disagreed_high_confidence} />
              <Stat label="Check failed" value={data.failed} />
            </div>
            <section className="mb-6 rounded-xl border border-gray-200 bg-white p-4">
              <h2 className="mb-2 text-sm font-semibold text-gray-900">Disagreements by route (rules → model)</h2>
              {Object.keys(data.disagreement_pairs).length ? (
                <ul className="text-sm text-gray-700">
                  {Object.entries(data.disagreement_pairs).map(([pair, count]) => (
                    <li key={pair}>
                      <span className="font-mono">{pair}</span>: {count}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-gray-500">No confident disagreements in this window.</p>
              )}
            </section>
            <section className="rounded-xl border border-gray-200 bg-white p-4">
              <h2 className="mb-2 text-sm font-semibold text-gray-900">Latest confident disagreements</h2>
              <table className="w-full text-left text-sm">
                <thead className="text-xs text-gray-500">
                  <tr>
                    <th className="py-1 pr-3">When</th>
                    <th className="py-1 pr-3">Customer message</th>
                    <th className="py-1 pr-3">Rules</th>
                    <th className="py-1 pr-3">Model</th>
                    <th className="py-1">Conversation</th>
                  </tr>
                </thead>
                <tbody>
                  {data.recent_disagreements.map((row, index) => (
                    <tr key={`${row.session_id}-${index}`} className="border-t border-gray-100 align-top">
                      <td className="py-2 pr-3 text-xs text-gray-500">{row.created_at?.slice(0, 16).replace("T", " ") ?? "—"}</td>
                      <td className="py-2 pr-3 text-gray-900">{row.customer_message ?? <span className="text-gray-400">(removed by retention)</span>}</td>
                      <td className="py-2 pr-3 font-mono text-xs">{row.routed_intent}</td>
                      <td className="py-2 pr-3 font-mono text-xs">{row.model_label}</td>
                      <td className="py-2">
                        {row.session_record_id ? (
                          <Link href={historyDetailHref("sales", String(row.session_record_id))} className="text-indigo-700 underline">
                            Open
                          </Link>
                        ) : (
                          <span className="text-gray-400">—</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </>
        ) : null}
      </main>
    </div>
  );
}
