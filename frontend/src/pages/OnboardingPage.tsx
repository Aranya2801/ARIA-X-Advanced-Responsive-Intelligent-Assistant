import { FormEvent, useEffect, useRef, useState } from "react";
import { api, User } from "../api";
import { Orb } from "../components/Orb";
import { useVoice } from "../hooks/useVoice";

/** First run: ARIA asks for your name, by voice if the browser allows it. */
export function OnboardingPage({ greeting, onDone }: { greeting: string; onDone: (u: User) => void }) {
  const [name, setName] = useState("");
  const [reply, setReply] = useState("");
  const spoke = useRef(false);
  const voice = useVoice((heard) => setName(heard.replace(/^(my name is|i am|i'm|call me|it's)\s+/i, "").trim()));

  useEffect(() => {
    // browsers block audio until the user has interacted, so this may stay silent
    if (!spoke.current) {
      spoke.current = true;
      voice.speak(greeting);
    }
  }, [greeting, voice]);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    const res = await api<{ user: User; greeting: string }>("/api/users/me", {
      method: "PATCH",
      body: JSON.stringify({ display_name: name.trim() }),
    });
    setReply(res.greeting);
    voice.speak(res.greeting);
    setTimeout(() => onDone(res.user), 2600);
  };

  const mode = voice.state === "listening" ? "listening" : voice.state === "speaking" ? "speaking" : "idle";

  return (
    <main className="center-page">
      <Orb mode={mode} level={voice.level} size={220} />
      <p className="greeting">{reply || greeting}</p>
      {!reply && (
        <form className="card onboarding" onSubmit={submit}>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Your name"
            maxLength={80}
            autoFocus
          />
          {voice.canListen && (
            <button
              type="button"
              className={`icon mic ${voice.state === "listening" ? "on" : ""}`}
              onClick={voice.state === "listening" ? voice.stopListening : voice.startListening}
              title="Say your name"
            >
              <svg viewBox="0 0 24 24" width="20" height="20">
                <rect x="9" y="3" width="6" height="11" rx="3" fill="none" stroke="currentColor" strokeWidth="1.8" />
                <path d="M5 11a7 7 0 0014 0M12 18v3" fill="none" stroke="currentColor" strokeWidth="1.8" />
              </svg>
            </button>
          )}
          <button className="primary">Continue</button>
        </form>
      )}
    </main>
  );
}
