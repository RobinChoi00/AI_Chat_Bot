import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import ChatRecordingNoticeBanner from "./ChatRecordingNoticeBanner";

describe("recording notice", () => {
  it("keeps the agreement visible until the customer accepts", () => {
    const html = renderToStaticMarkup(
      <ChatRecordingNoticeBanner consentAccepted={false} conversationStarted onAccept={vi.fn()} />,
    );
    expect(html).toContain("I Agree");
    expect(html).toContain("Privacy Policy");
    expect(html).not.toContain("Chat recorded");
  });

  it("stays open after agreement until the customer has sent a message", () => {
    const html = renderToStaticMarkup(
      <ChatRecordingNoticeBanner consentAccepted conversationStarted={false} onAccept={vi.fn()} />,
    );
    expect(html).toContain("Privacy Policy");
    expect(html).toContain("Hide");
    expect(html).not.toContain("I Agree");
  });

  it("collapses to one line once the conversation has started", () => {
    const html = renderToStaticMarkup(
      <ChatRecordingNoticeBanner consentAccepted conversationStarted onAccept={vi.fn()} />,
    );
    expect(html).toContain("Chat recorded");
    expect(html).toContain("Privacy");
    expect(html).not.toContain("I Agree");
    expect(html).not.toContain("This chat is recorded and stored");
  });
});
