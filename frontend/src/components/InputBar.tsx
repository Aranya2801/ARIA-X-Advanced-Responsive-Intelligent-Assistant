import { FormEvent, useRef, useState } from "react";

interface Props {
  disabled: boolean;
  listening: boolean;
  canListen: boolean;
  voiceReplies: boolean;
  onSend: (text: string, image?: string) => void;
  onMic: () => void;
  onToggleVoice: () => void;
}

const MAX_SIDE = 1280;

/** Downscale before sending; phone photos are 4000px+ and the model doesn't need that. */
async function toDataUrl(file: File): Promise<string> {
  const img = await createImageBitmap(file);
  const scale = Math.min(1, MAX_SIDE / Math.max(img.width, img.height));
  const c = document.createElement("canvas");
  c.width = Math.round(img.width * scale);
  c.height = Math.round(img.height * scale);
  c.getContext("2d")!.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.85);
}

export function InputBar({ disabled, listening, canListen, voiceReplies, onSend, onMic, onToggleVoice }: Props) {
  const [text, setText] = useState("");
  const [image, setImage] = useState<string | undefined>();
  const fileInput = useRef<HTMLInputElement>(null);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const t = text.trim() || (image ? "What's in this image?" : "");
    if (!t || disabled) return;
    onSend(t, image);
    setText("");
    setImage(undefined);
  };

  return (
    <form className="inputbar" onSubmit={submit}>
      {image && (
        <div className="attachment">
          <img src={image} alt="" />
          <button type="button" onClick={() => setImage(undefined)} aria-label="remove image">
            ×
          </button>
        </div>
      )}
      <button
        type="button"
        className="icon"
        title="Attach an image"
        onClick={() => fileInput.current?.click()}
      >
        <svg viewBox="0 0 24 24" width="20" height="20">
          <path d="M16.5 6.5l-7.8 7.8a2 2 0 102.8 2.8l8-8a4 4 0 10-5.6-5.6l-8.2 8.2a6 6 0 108.5 8.5L20 14"
            fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        </svg>
      </button>
      <input
        ref={fileInput}
        type="file"
        accept="image/*"
        capture="environment"
        hidden
        onChange={async (e) => {
          const f = e.target.files?.[0];
          if (f) setImage(await toDataUrl(f));
          e.target.value = "";
        }}
      />
      <input
        className="text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder={listening ? "Listening…" : "Type or press the mic"}
        maxLength={8000}
        autoFocus
      />
      <button
        type="button"
        className={`icon mic ${listening ? "on" : ""}`}
        onClick={onMic}
        disabled={!canListen}
        title={canListen ? "Speak" : "Speech recognition not available here"}
      >
        <svg viewBox="0 0 24 24" width="20" height="20">
          <rect x="9" y="3" width="6" height="11" rx="3" fill="none" stroke="currentColor" strokeWidth="1.8" />
          <path d="M5 11a7 7 0 0014 0M12 18v3" fill="none" stroke="currentColor" strokeWidth="1.8"
            strokeLinecap="round" />
        </svg>
      </button>
      <button
        type="button"
        className={`icon ${voiceReplies ? "on" : ""}`}
        onClick={onToggleVoice}
        title={voiceReplies ? "Spoken replies on" : "Spoken replies off"}
      >
        <svg viewBox="0 0 24 24" width="20" height="20">
          <path d="M4 9v6h4l5 4V5L8 9H4z" fill="none" stroke="currentColor" strokeWidth="1.8"
            strokeLinejoin="round" />
          {voiceReplies ? (
            <path d="M16.5 8.5a5 5 0 010 7M19 6a8.5 8.5 0 010 12" fill="none" stroke="currentColor"
              strokeWidth="1.8" strokeLinecap="round" />
          ) : (
            <path d="M17 9l5 6M22 9l-5 6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
          )}
        </svg>
      </button>
      <button className="send" disabled={disabled || (!text.trim() && !image)}>
        Send
      </button>
    </form>
  );
}
