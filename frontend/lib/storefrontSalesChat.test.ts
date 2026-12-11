import { afterEach, describe, expect, it, vi } from "vitest";
import { openStorefrontSalesChat, watchStorefrontSalesChat } from "./storefrontSalesChat";

type Listener = (event: { source: unknown; data: unknown }) => void;

function embeddedWindow() {
  const parent = { postMessage: vi.fn() };
  const listeners: Listener[] = [];
  const win = {
    parent,
    addEventListener: vi.fn((_type: string, fn: Listener) => listeners.push(fn)),
    removeEventListener: vi.fn(),
  };
  vi.stubGlobal("window", win);
  return { parent, deliver: (source: unknown, data: unknown) => listeners.forEach((fn) => fn({ source, data })) };
}

afterEach(() => vi.unstubAllGlobals());

describe("storefront Sales chat bridge", () => {
  it("asks the storefront whether its Sales chat is on the page and follows the answer", () => {
    const { parent, deliver } = embeddedWindow();
    const onChange = vi.fn();
    watchStorefrontSalesChat(onChange);
    expect(parent.postMessage).toHaveBeenCalledWith({ type: "osaki-warranty-host-query" }, "*");

    deliver(parent, { type: "osaki-warranty-host", salesChat: true });
    expect(onChange).toHaveBeenLastCalledWith(true);
    deliver(parent, { type: "osaki-warranty-host", salesChat: false });
    expect(onChange).toHaveBeenLastCalledWith(false);
  });

  it("ignores availability claims from anything but the storefront page", () => {
    const { deliver } = embeddedWindow();
    const onChange = vi.fn();
    watchStorefrontSalesChat(onChange);
    deliver({}, { type: "osaki-warranty-host", salesChat: true });
    deliver(window.parent, { type: "osaki-warranty-host", salesChat: "yes" });
    expect(onChange).not.toHaveBeenCalledWith(true);
  });

  it("asks the storefront to open its Sales chat without sending the customer's words", () => {
    const { parent } = embeddedWindow();
    openStorefrontSalesChat();
    expect(parent.postMessage).toHaveBeenCalledWith({ type: "osaki-warranty-open-sales-chat" }, "*");
  });

  it("does nothing outside the storefront iframe", () => {
    const self: Record<string, unknown> = { addEventListener: vi.fn(), removeEventListener: vi.fn() };
    self.parent = self;
    vi.stubGlobal("window", self);
    const onChange = vi.fn();
    watchStorefrontSalesChat(onChange)();
    openStorefrontSalesChat();
    expect(self.addEventListener).not.toHaveBeenCalled();
  });
});
