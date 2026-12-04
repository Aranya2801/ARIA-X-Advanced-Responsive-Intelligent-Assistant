import { useCallback, useEffect, useRef, useState } from "react";
import { setToken, User } from "../api";
import { ChatPanel } from "../components/ChatPanel";
import { InputBar } from "../components/InputBar";
import { Orb, OrbMode } from "../components/Orb";
import { SidePanel } from "../components/SidePanel";
import { ChatMessage, useChatSocket } from "../hooks/useChatSocket";
import { useVoice } from "../hooks/useVoice";

function loadPref(key: string, fallback: boolean) {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : v === "1";
  } catch {
    return fallback;
  }
}

export function Dashboard({ user, greeting }: { user: User; greeting: string }) {
  const [voiceReplies, setVoiceReplies] = useState(() => loadPref("aria.voice", true));
  const [refreshKey, setRefreshKey] = useState(0);
  const lastWasVoice = useRef(false);
  const greeted = useRef(false);

  const voice = useVoice((text) => {
    lastWasVoice.current = true;
    chat.send(text);
  });

  const onReply = useCallback(
    (m: ChatMessage) => {
      setRefreshKey((k) => k + 1);
      // Code and documents are for reading. Speak short conversational replies,
      // and always answer out loud when the question was spoken.
      if (voiceReplies && (m.info?.speak || lastWasVoice.current)) voice.speak(m.text);
      lastWasVoice.current = false;
    },
    [voiceReplies, voice],
  );

  const chat = useChatSocket(onReply);

  useEffect(() => {
    try {
      localStorage.setItem("aria.voice", voiceReplies ? "1" : "0");
    } catch {
      /* ignore */
    }
  }, [voiceReplies]);

  useEffect(() => {
    if (!greeted.current && voiceReplies) {
      greeted.current = true;
      voice.speak(greeting);
    }
  }, [greeting, voiceReplies, voice]);

  const mode: OrbMode =
    voice.state === "listening"
      ? "listening"
      : voice.state === "speaking"
        ? "speaking"
        : chat.busy || voice.state === "transcribing"
          ? "thinking"
          : "idle";

  const statusText = {
    listening: "Listening",
    thinking: chat.route ? `Thinking · ${chat.route.intent}` : "Thinking",
    speaking: "Speaking",
    idle: chat.status === "open" ? "Ready" : chat.status === "connecting" ? "Connecting…" : "Offline, retrying",
  }[mode];

  return (
    <div className="app">
      <header className="topbar">
        <span className="wordmark small">ARIA</span>
        <span className={`dot ${chat.status}`} title={`connection: ${chat.status}`} />
        <span className="status">{statusText}</span>
        <div className="spacer" />
        {voice.wakeSupported && (
          <label className="toggle" title='Say "Aria, ..." to talk hands-free (Chrome/Edge only)'>
            <input type="checkbox" checked={voice.wakeOn} onChange={(e) => voice.setWakeOn(e.target.checked)} />
            Wake word
          </label>
        )}
        <span className="user">{user.display_name}</span>
        <button
          className="link"
          onClick={() => {
            setToken(null);
            location.reload();
          }}
        >
          Sign out
        </button>
      </header>

      <SidePanel refreshKey={refreshKey} />

      <main className="main">
        <div className="orb-wrap" onClick={() => (voice.state === "speaking" ? voice.stopSpeaking() : null)}>
          <Orb mode={mode} level={voice.level} size={chat.messages.length ? 150 : 240} />
          {!chat.messages.length && <p className="greeting">{greeting}</p>}
        </div>
        <ChatPanel messages={chat.messages} />
        {voice.error && <p className="error inline">{voice.error}</p>}
        <InputBar
          disabled={chat.status !== "open" || chat.busy}
          listening={voice.state === "listening"}
          canListen={voice.canListen}
          voiceReplies={voiceReplies}
          onSend={(t, img) => {
            lastWasVoice.current = false;
            chat.send(t, img);
          }}
          onMic={voice.state === "listening" ? voice.stopListening : voice.startListening}
          onToggleVoice={() => {
            if (voiceReplies) voice.stopSpeaking();
            setVoiceReplies(!voiceReplies);
          }}
        />
      </main>
    </div>
  );
}
