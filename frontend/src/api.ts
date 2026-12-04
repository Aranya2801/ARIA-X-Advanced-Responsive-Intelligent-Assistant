const TOKEN_KEY = "aria.token";

export const TZ = Intl.DateTimeFormat().resolvedOptions().timeZone;

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string | null) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* private mode etc. - the session just won't persist */
  }
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export async function api<T = unknown>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");

  const res = await fetch(path, { ...init, headers });
  if (res.status === 401) setToken(null);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : body.detail?.[0]?.msg ?? msg;
    } catch {
      /* not json */
    }
    throw new ApiError(res.status, msg);
  }
  if (res.status === 204) return undefined as T;
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("json") ? res.json() : res.blob()) as Promise<T>;
}

export interface User {
  id: number;
  email: string;
  display_name: string | null;
}

export interface Task {
  id: number;
  title: string;
  due_at: string | null;
  done: boolean;
}

export interface MemoryItem {
  id: number;
  text: string;
  display: string;
  kind: string;
  importance: number;
}

export interface TurnInfo {
  intent: string;
  stage: string;
  confidence?: number;
  provider: string;
  first_token_ms: number;
  total_ms: number;
  memories_used: string[];
  learned: string[];
  speak: boolean;
  sources?: { title: string; url: string }[];
}
