import { useCallback, useEffect, useState } from "react";
import { api, MemoryItem, Task } from "../api";

function when(iso: string | null) {
  if (!iso) return "";
  const d = new Date(iso);
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  const time = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return sameDay ? time : `${d.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" })} ${time}`;
}

/** Tasks and memories. Refetches whenever `refreshKey` changes (after each reply). */
export function SidePanel({ refreshKey }: { refreshKey: number }) {
  const [tab, setTab] = useState<"tasks" | "memory">("tasks");
  const [tasks, setTasks] = useState<Task[]>([]);
  const [memories, setMemories] = useState<MemoryItem[]>([]);

  const load = useCallback(() => {
    api<Task[]>("/api/tasks").then(setTasks).catch(() => {});
    api<MemoryItem[]>("/api/memories").then(setMemories).catch(() => {});
  }, []);

  useEffect(() => {
    load();
  }, [load, refreshKey]);

  const toggle = async (t: Task) => {
    await api(`/api/tasks/${t.id}`, { method: "PATCH", body: JSON.stringify({ done: !t.done }) });
    load();
  };
  const removeMemory = async (m: MemoryItem) => {
    await api(`/api/memories/${m.id}`, { method: "DELETE" });
    load();
  };

  return (
    <aside className="side">
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === "tasks"} onClick={() => setTab("tasks")}>
          Tasks <span className="count">{tasks.length}</span>
        </button>
        <button role="tab" aria-selected={tab === "memory"} onClick={() => setTab("memory")}>
          Memory <span className="count">{memories.length}</span>
        </button>
      </div>

      {tab === "tasks" && (
        <ul className="list">
          {!tasks.length && <li className="muted">Nothing on your list.</li>}
          {tasks.map((t) => (
            <li key={t.id}>
              <label>
                <input type="checkbox" checked={t.done} onChange={() => toggle(t)} />
                <span>{t.title}</span>
              </label>
              {t.due_at && <small>{when(t.due_at)}</small>}
            </li>
          ))}
        </ul>
      )}

      {tab === "memory" && (
        <ul className="list">
          {!memories.length && <li className="muted">Tell me something about yourself and I'll keep it here.</li>}
          {memories.map((m) => (
            <li key={m.id} className="memory">
              <span>{m.display}</span>
              <button className="x" onClick={() => removeMemory(m)} title="Forget this">
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
    </aside>
  );
}
