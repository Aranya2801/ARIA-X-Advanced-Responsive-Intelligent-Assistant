import { useEffect, useRef } from "react";
import type { ChatMessage } from "../hooks/useChatSocket";

/** Tiny markdown: code blocks, inline code, bold and links. Enough for replies. */
function render(text: string) {
  const parts = text.split(/```(\w*)\n?([\s\S]*?)(?:```|$)/g);
  const out: JSX.Element[] = [];
  for (let i = 0; i < parts.length; i += 3) {
    if (parts[i]) out.push(<span key={i}>{inline(parts[i])}</span>);
    if (parts[i + 2] !== undefined) {
      out.push(
        <pre key={i + 2} data-lang={parts[i + 1] || undefined}>
          <code>{parts[i + 2].replace(/\n$/, "")}</code>
        </pre>,
      );
    }
  }
  return out;
}

function inline(s: string) {
  return s.split(/(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\(https?:\/\/[^)]+\))/g).map((p, i) => {
    if (p.startsWith("`")) return <code key={i}>{p.slice(1, -1)}</code>;
    if (p.startsWith("**")) return <strong key={i}>{p.slice(2, -2)}</strong>;
    const link = p.match(/^\[([^\]]+)\]\((.+)\)$/);
    if (link)
      return (
        <a key={i} href={link[2]} target="_blank" rel="noreferrer">
          {link[1]}
        </a>
      );
    return p;
  });
}

export function ChatPanel({ messages }: { messages: ChatMessage[] }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // block body on purpose: newer Chromium returns a promise from
    // scrollIntoView, and React would try to call it as a cleanup function
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  if (!messages.length) {
    return (
      <div className="chat empty">
        <p>Try "remind me to call mom at 7", "remember that I'm vegetarian" or "plan my week".</p>
      </div>
    );
  }

  return (
    <div className="chat" aria-live="polite">
      {messages.map((m) => (
        <div key={m.id} className={`msg ${m.role}`}>
          {m.image && <img src={m.image} alt="attached" className="msg-img" />}
          <div className="bubble">
            {m.text ? render(m.text) : m.pending ? <span className="dots" aria-label="thinking" /> : null}
          </div>
          {m.info && (
            <div className="meta">
              <span title="where the router sent this">
                {m.info.intent} · {m.info.stage}
              </span>
              <span>{m.info.provider}</span>
              <span title="time to first token">
                {m.info.first_token_ms < 1 ? "<1" : Math.round(m.info.first_token_ms)} ms
              </span>
              {m.info.memories_used.length > 0 && (
                <span title={m.info.memories_used.join("\n")}>
                  {m.info.memories_used.length} memor{m.info.memories_used.length > 1 ? "ies" : "y"}
                </span>
              )}
              {m.info.learned.length > 0 && <span title={m.info.learned.join("\n")}>learned something</span>}
            </div>
          )}
          {m.info?.sources && m.info.sources.length > 0 && (
            <ol className="sources">
              {m.info.sources.map((s) => (
                <li key={s.url}>
                  <a href={s.url} target="_blank" rel="noreferrer">
                    {s.title}
                  </a>
                </li>
              ))}
            </ol>
          )}
        </div>
      ))}
      <div ref={end} />
    </div>
  );
}
