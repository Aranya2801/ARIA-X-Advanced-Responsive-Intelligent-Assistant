import { useCallback, useEffect, useRef, useState } from "react";
import { getToken, TurnInfo, TZ } from "../api";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  image?: string;
  info?: TurnInfo;
  pending?: boolean;
}

type Status = "connecting" | "open" | "closed";

const SESSION_KEY = "aria.session";

function loadSession(): string | null {
  try {
    return sessionStorage.getItem(SESSION_KEY);
  } catch {
    return null;
  }
}

/**
 * One websocket for the whole dashboard. Reconnects with backoff, keeps the
 * same session id across reconnects so short-term context isn't lost.
 */
export function useChatSocket(onReply: (msg: ChatMessage) => void) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [status, setStatus] = useState<Status>("connecting");
  const [busy, setBusy] = useState(false);
  const [route, setRoute] = useState<{ intent: string; stage: string; confidence: number } | null>(null);
  const ws = useRef<WebSocket | null>(null);
  const retry = useRef(0);
  const session = useRef<string | null>(loadSession());
  const onReplyRef = useRef(onReply);
  onReplyRef.current = onReply;

  const connect = useCallback(() => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const q = new URLSearchParams({ token: getToken() ?? "", tz: TZ });
    if (session.current) q.set("session", session.current);
    const sock = new WebSocket(`${proto}://${location.host}/ws/chat?${q}`);
    ws.current = sock;
    setStatus("connecting");

    sock.onopen = () => {
      retry.current = 0;
      setStatus("open");
    };
    sock.onclose = (e) => {
      setStatus("closed");
      setBusy(false);
      if (e.code === 4401) return; // bad token, App will send us to login
      const wait = Math.min(1000 * 2 ** retry.current++, 15000);
      setTimeout(() => ws.current === sock && connect(), wait);
    };
    sock.onmessage = (e) => {
      const ev = JSON.parse(e.data);
      switch (ev.type) {
        case "ready":
          session.current = ev.session_id;
          try {
            sessionStorage.setItem(SESSION_KEY, ev.session_id);
          } catch {
            /* ignore */
          }
          break;
        case "route":
          setRoute({ intent: ev.intent, stage: ev.stage, confidence: ev.confidence });
          setMessages((m) => [...m, { id: crypto.randomUUID(), role: "assistant", text: "", pending: true }]);
          break;
        case "token":
          setMessages((m) => {
            const last = m[m.length - 1];
            if (!last || last.role !== "assistant") return m;
            return [...m.slice(0, -1), { ...last, text: last.text + ev.text }];
          });
          break;
        case "done":
          setBusy(false);
          setMessages((m) => {
            const last = m[m.length - 1];
            if (!last || last.role !== "assistant") return m;
            const done = { ...last, pending: false, info: { ...ev, confidence: undefined } as TurnInfo };
            queueMicrotask(() => onReplyRef.current(done));
            return [...m.slice(0, -1), done];
          });
          break;
      }
    };
  }, []);

  useEffect(() => {
    connect();
    const ping = setInterval(() => {
      if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify({ type: "ping" }));
    }, 25000);
    return () => {
      clearInterval(ping);
      const s = ws.current;
      ws.current = null;
      s?.close();
    };
  }, [connect]);

  const send = useCallback((text: string, image?: string) => {
    const sock = ws.current;
    if (!text.trim() || !sock || sock.readyState !== WebSocket.OPEN) return false;
    setMessages((m) => [...m, { id: crypto.randomUUID(), role: "user", text, image }]);
    setBusy(true);
    sock.send(JSON.stringify({ text, images: image ? [image] : [] }));
    return true;
  }, []);

  return { messages, status, busy, route, send };
}
