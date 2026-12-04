import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";

// The Web Speech API isn't in TypeScript's DOM types yet, hence the `any`.
type SR = any;
const SpeechRecognitionCtor: SR =
  (window as SR).SpeechRecognition || (window as SR).webkitSpeechRecognition || null;

export type VoiceState = "idle" | "listening" | "transcribing" | "speaking";

interface Caps {
  stt: "openai" | "browser";
  tts: "elevenlabs" | "openai" | "browser";
}

const WAKE = /\b(?:hey |ok |okay )?(?:aria|area|arya|maria)\b[,.]?\s*/i;

/**
 * Speech in/out. Uses the server (Whisper / ElevenLabs) when it has keys,
 * otherwise the browser's own speech recognition and synthesis.
 */
export function useVoice(onTranscript: (text: string) => void) {
  const [state, setState] = useState<VoiceState>("idle");
  const [level, setLevel] = useState(0);
  const [caps, setCaps] = useState<Caps>({ stt: "browser", tts: "browser" });
  const [wakeOn, setWakeOn] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const recorder = useRef<MediaRecorder | null>(null);
  const recog = useRef<SR>(null);
  const wakeRecog = useRef<SR>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const meter = useRef<{ ctx: AudioContext; stop: () => void } | null>(null);
  const onTextRef = useRef(onTranscript);
  onTextRef.current = onTranscript;

  useEffect(() => {
    api<Caps>("/api/voice/capabilities").then(setCaps).catch(() => {});
  }, []);

  const canListen = caps.stt === "openai" ? !!navigator.mediaDevices : !!SpeechRecognitionCtor;

  // mic level for the orb animation
  const startMeter = (stream: MediaStream) => {
    const ctx = new AudioContext();
    const an = ctx.createAnalyser();
    an.fftSize = 512;
    ctx.createMediaStreamSource(stream).connect(an);
    const buf = new Uint8Array(an.fftSize);
    let raf = 0;
    const tick = () => {
      an.getByteTimeDomainData(buf);
      let sum = 0;
      for (const v of buf) sum += ((v - 128) / 128) ** 2;
      setLevel(Math.min(1, Math.sqrt(sum / buf.length) * 4));
      raf = requestAnimationFrame(tick);
    };
    tick();
    meter.current = {
      ctx,
      stop: () => {
        cancelAnimationFrame(raf);
        ctx.close();
        stream.getTracks().forEach((t) => t.stop());
        setLevel(0);
      },
    };
  };

  const stopMeter = () => {
    meter.current?.stop();
    meter.current = null;
  };

  const startServerStt = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    startMeter(stream);
    const mime = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "audio/mp4";
    const rec = new MediaRecorder(stream, { mimeType: mime });
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = async () => {
      stopMeter();
      setState("transcribing");
      try {
        const form = new FormData();
        form.append("audio", new Blob(chunks, { type: mime }), `speech.${mime.split("/")[1]}`);
        const { text } = await api<{ text: string }>("/api/voice/transcribe", { method: "POST", body: form });
        if (text) onTextRef.current(text);
      } catch (e) {
        setError((e as Error).message);
      }
      setState("idle");
    };
    rec.start();
    recorder.current = rec;
    setState("listening");
  };

  const startBrowserStt = async () => {
    const r = new SpeechRecognitionCtor();
    r.lang = navigator.language || "en-US";
    r.interimResults = false;
    r.maxAlternatives = 1;
    r.onresult = (e: SR) => {
      const text = e.results[0][0].transcript;
      if (text) onTextRef.current(text);
    };
    r.onerror = (e: SR) => e.error !== "no-speech" && e.error !== "aborted" && setError(`Mic: ${e.error}`);
    r.onend = () => {
      stopMeter();
      setState("idle");
    };
    try {
      startMeter(await navigator.mediaDevices.getUserMedia({ audio: true }));
    } catch {
      /* meter is cosmetic */
    }
    r.start();
    recog.current = r;
    setState("listening");
  };

  const startListening = useCallback(async () => {
    setError(null);
    stopSpeaking();
    try {
      if (caps.stt === "openai") await startServerStt();
      else if (SpeechRecognitionCtor) await startBrowserStt();
      else setError("This browser has no speech recognition. Try Chrome or Edge, or add an OpenAI key.");
    } catch (e) {
      setError(`Microphone: ${(e as Error).message}`);
      setState("idle");
    }
  }, [caps]);

  const stopListening = useCallback(() => {
    recorder.current?.state === "recording" && recorder.current.stop();
    recog.current?.stop();
  }, []);

  const stopSpeaking = useCallback(() => {
    audio.current?.pause();
    audio.current = null;
    window.speechSynthesis?.cancel();
    setState((s) => (s === "speaking" ? "idle" : s));
  }, []);

  const speak = useCallback(
    async (text: string) => {
      stopSpeaking();
      if (!text.trim()) return;
      setState("speaking");
      try {
        if (caps.tts !== "browser") {
          const blob = await api<Blob | undefined>("/api/voice/speak", {
            method: "POST",
            body: JSON.stringify({ text }),
          });
          if (blob) {
            const url = URL.createObjectURL(blob);
            const a = new Audio(url);
            audio.current = a;
            a.onended = a.onerror = () => {
              URL.revokeObjectURL(url);
              setState("idle");
            };
            await a.play();
            return;
          }
        }
      } catch {
        /* fall through to the browser voice */
      }
      if (!window.speechSynthesis) return setState("idle");
      const u = new SpeechSynthesisUtterance(text.replace(/[*_`#>]/g, ""));
      const voices = speechSynthesis.getVoices();
      u.voice =
        voices.find((v) => /female|samantha|zira|aria|jenny|google uk english female/i.test(v.name)) ??
        voices.find((v) => v.lang.startsWith("en")) ??
        null;
      u.rate = 1.02;
      u.onend = u.onerror = () => setState("idle");
      speechSynthesis.speak(u);
    },
    [caps, stopSpeaking],
  );

  // Wake word: continuous browser recognition, only in Chrome/Edge. It listens
  // for "aria ..." and treats the rest of the sentence as the command.
  useEffect(() => {
    if (!wakeOn || !SpeechRecognitionCtor) return;
    let stopped = false;
    const r = new SpeechRecognitionCtor();
    r.continuous = true;
    r.interimResults = false;
    r.lang = navigator.language || "en-US";
    r.onresult = (e: SR) => {
      const said: string = e.results[e.results.length - 1][0].transcript.trim();
      const m = said.match(WAKE);
      if (!m) return;
      const rest = said.slice((m.index ?? 0) + m[0].length).trim();
      if (rest.length > 2) onTextRef.current(rest);
      else {
        r.stop(); // free the mic, then take one full command
        setTimeout(() => startListening(), 250);
      }
    };
    r.onend = () => {
      if (!stopped) setTimeout(() => !stopped && wakeRecog.current === r && r.start(), 600);
    };
    r.start();
    wakeRecog.current = r;
    return () => {
      stopped = true;
      wakeRecog.current = null;
      r.stop();
    };
  }, [wakeOn, startListening]);

  return {
    state,
    level,
    caps,
    error,
    canListen,
    wakeSupported: !!SpeechRecognitionCtor,
    wakeOn,
    setWakeOn,
    startListening,
    stopListening,
    speak,
    stopSpeaking,
  };
}
