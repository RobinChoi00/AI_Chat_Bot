/**
 * The warranty chat runs in an iframe on the storefront, next to the Sales chat
 * (Tidio). The storefront launcher tells us whether that Sales chat is on the
 * page, and opens it when the shopper asks. See public/warranty-launcher.js.
 */
const HOST_STATUS = "osaki-warranty-host";
const HOST_QUERY = "osaki-warranty-host-query";
const OPEN_SALES_CHAT = "osaki-warranty-open-sales-chat";

function embedded(): boolean {
  return typeof window !== "undefined" && Boolean(window.parent) && window.parent !== window;
}

/** Calls back with whether the page's Sales chat can be opened; returns an unsubscribe. */
export function watchStorefrontSalesChat(onChange: (available: boolean) => void): () => void {
  if (!embedded()) return () => {};
  const onMessage = (event: MessageEvent) => {
    if (event.source !== window.parent) return;
    const data = event.data as { type?: unknown; salesChat?: unknown } | null;
    if (!data || data.type !== HOST_STATUS) return;
    onChange(data.salesChat === true);
  };
  window.addEventListener("message", onMessage);
  // The launcher also announces on iframe load; ask in case we mounted later.
  window.parent.postMessage({ type: HOST_QUERY }, "*");
  return () => window.removeEventListener("message", onMessage);
}

/** Ask the storefront to close this panel and open its Sales chat. Carries no customer text. */
export function openStorefrontSalesChat(): void {
  if (!embedded()) return;
  window.parent.postMessage({ type: OPEN_SALES_CHAT }, "*");
}
