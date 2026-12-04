import { useEffect, useState } from "react";
import { api, getToken, TZ, User } from "./api";
import { Dashboard } from "./pages/Dashboard";
import { LoginPage } from "./pages/LoginPage";
import { OnboardingPage } from "./pages/OnboardingPage";

type Phase =
  | { kind: "loading" }
  | { kind: "login" }
  | { kind: "onboarding"; greeting: string }
  | { kind: "ready"; user: User; greeting: string };

export default function App() {
  const [phase, setPhase] = useState<Phase>({ kind: "loading" });

  const enter = async () => {
    try {
      const [user, g] = await Promise.all([
        api<User>("/api/users/me"),
        api<{ text: string; needs_name: boolean }>(`/api/greeting?tz=${encodeURIComponent(TZ)}`),
      ]);
      setPhase(g.needs_name ? { kind: "onboarding", greeting: g.text } : { kind: "ready", user, greeting: g.text });
    } catch {
      setPhase({ kind: "login" });
    }
  };

  useEffect(() => {
    getToken() ? enter() : setPhase({ kind: "login" });
  }, []);

  switch (phase.kind) {
    case "loading":
      return <div className="center-page muted">Loading…</div>;
    case "login":
      return <LoginPage onDone={enter} />;
    case "onboarding":
      return (
        <OnboardingPage
          greeting={phase.greeting}
          onDone={(user) => setPhase({ kind: "ready", user, greeting: `I'm ready whenever you need me, ${user.display_name}.` })}
        />
      );
    case "ready":
      return <Dashboard user={phase.user} greeting={phase.greeting} />;
  }
}
