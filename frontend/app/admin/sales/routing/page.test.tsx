import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("next/link", () => ({
  default: ({ href, children, "aria-current": current }: { href: string; children: ReactNode; "aria-current"?: "page" }) => <a href={href} aria-current={current}>{children}</a>,
}));
vi.mock("@/lib/backendUrl", () => ({ getBackendUrl: () => "http://backend.test" }));

import AdminSalesRoutingPage, { dynamic, type RouteCheckSummary } from "./page";

function summary(): RouteCheckSummary {
  return {
    days: 14, checked: 20, failed: 1, agreed: 15, disagreed: 4, disagreed_high_confidence: 3,
    by_route: { warranty_redirect: 18, human: 2 },
    disagreement_pairs: { "warranty_redirect -> contact": 2, "warranty_redirect -> specs": 1 },
    recent_disagreements: [
      { created_at: "2026-12-17T10:30:00-06:00", session_id: "s-1", session_record_id: 41, routed_intent: "warranty_redirect",
        model_label: "contact", handoff: false, customer_message: "your phone lines are not working" },
      { created_at: null, session_id: "s-2", session_record_id: null, routed_intent: "warranty_redirect",
        model_label: "specs", handoff: false, customer_message: null },
    ],
  };
}

const fetchMock = vi.fn();

beforeEach(() => {
  vi.stubEnv("ADMIN_API_KEY", "routing-page-test-admin-secret");
  vi.stubGlobal("fetch", fetchMock);
  fetchMock.mockResolvedValue(Response.json(summary()));
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

async function render(params: { days?: string } = {}) {
  return renderToStaticMarkup(await AdminSalesRoutingPage({ searchParams: Promise.resolve(params) }));
}

describe("Sales routing check", () => {
  it("loads 14 days by default and shows agreement and disagreements", async () => {
    expect(dynamic).toBe("force-dynamic");
    const html = await render();
    expect(fetchMock).toHaveBeenCalledWith("http://backend.test/admin/sales/route-checks?days=14", expect.objectContaining({
      cache: "no-store", headers: { "X-Admin-Key": "routing-page-test-admin-secret" },
    }));
    expect(html).toContain("79%");
    expect(html).toContain("warranty_redirect -&gt; contact");
    expect(html).toContain("your phone lines are not working");
    expect(html).toContain('href="/admin/history/sales/41"');
    expect(html).toContain("(removed by retention)");
    expect(html).not.toContain("routing-page-test-admin-secret");
  });

  it("accepts only the offered time windows", async () => {
    await render({ days: "30" });
    expect(fetchMock.mock.calls[0][0]).toBe("http://backend.test/admin/sales/route-checks?days=30");
    fetchMock.mockClear();
    await render({ days: "365" });
    expect(fetchMock.mock.calls[0][0]).toBe("http://backend.test/admin/sales/route-checks?days=14");
  });

  it("says when the backend has no routing checks yet", async () => {
    fetchMock.mockResolvedValue(new Response("", { status: 404 }));
    expect(await render()).toContain("The backend must be updated before routing checks are available.");
  });
});
