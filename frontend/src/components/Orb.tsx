import { useEffect, useRef } from "react";

export type OrbMode = "idle" | "listening" | "thinking" | "speaking";

const COLORS: Record<OrbMode, [number, number, number]> = {
  idle: [56, 214, 255],
  listening: [80, 255, 200],
  thinking: [150, 120, 255],
  speaking: [56, 214, 255],
};

/**
 * The animated circle in the middle. Plain canvas, no libraries. The ring
 * wobbles with mic level while listening, pulses while thinking and breathes
 * while speaking.
 */
export function Orb({ mode, level = 0, size = 260 }: { mode: OrbMode; level?: number; size?: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const state = useRef({ mode, level, color: [...COLORS.idle] });
  state.current.mode = mode;
  state.current.level = level;

  useEffect(() => {
    const c = canvas.current!;
    const ctx = c.getContext("2d")!;
    const dpr = window.devicePixelRatio || 1;
    c.width = c.height = size * dpr;
    ctx.scale(dpr, dpr);
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let raf = 0;
    let t = 0;

    const draw = () => {
      const { mode, level, color } = state.current;
      const target = COLORS[mode];
      for (let i = 0; i < 3; i++) color[i] += (target[i] - color[i]) * 0.08;
      const [r, g, b] = color.map(Math.round);
      t += reduceMotion ? 0.002 : 0.016;

      const cx = size / 2;
      const base = size * 0.27;
      let amp = 2;
      if (mode === "listening") amp = 4 + level * 26;
      if (mode === "thinking") amp = 3 + Math.sin(t * 6) * 3;
      if (mode === "speaking") amp = 6 + Math.abs(Math.sin(t * 9)) * 8;

      ctx.clearRect(0, 0, size, size);

      const glow = ctx.createRadialGradient(cx, cx, base * 0.2, cx, cx, base * 1.8);
      glow.addColorStop(0, `rgba(${r},${g},${b},0.35)`);
      glow.addColorStop(1, `rgba(${r},${g},${b},0)`);
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, size, size);

      for (let ring = 0; ring < 3; ring++) {
        ctx.beginPath();
        const steps = 120;
        for (let i = 0; i <= steps; i++) {
          const a = (i / steps) * Math.PI * 2;
          const wobble =
            Math.sin(a * (3 + ring) + t * (1.4 + ring * 0.5)) * amp * (1 - ring * 0.25) +
            Math.sin(a * 7 - t * 2) * amp * 0.25;
          const rad = base + ring * 9 + wobble;
          const x = cx + Math.cos(a) * rad;
          const y = cx + Math.sin(a) * rad;
          i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        }
        ctx.strokeStyle = `rgba(${r},${g},${b},${0.85 - ring * 0.28})`;
        ctx.lineWidth = 2 - ring * 0.5;
        ctx.stroke();
      }

      const core = ctx.createRadialGradient(cx, cx, 0, cx, cx, base * 0.75);
      core.addColorStop(0, `rgba(255,255,255,0.9)`);
      core.addColorStop(0.25, `rgba(${r},${g},${b},0.65)`);
      core.addColorStop(1, `rgba(${r},${g},${b},0.04)`);
      ctx.fillStyle = core;
      ctx.beginPath();
      ctx.arc(cx, cx, base * 0.75 + (mode === "speaking" ? amp * 0.4 : 0), 0, Math.PI * 2);
      ctx.fill();

      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [size]);

  return <canvas ref={canvas} className="orb" style={{ width: size, height: size }} aria-hidden />;
}
