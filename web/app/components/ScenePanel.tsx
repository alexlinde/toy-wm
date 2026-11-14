"use client";

import { RefObject } from "react";
import { HI } from "../../lib/raster";
import { UI } from "../content";
import styles from "./viewer.module.css";

export type Phase =
  | "loading" | "ready" | "running" | "success" | "timeout" | "error";

export interface PanelState {
  phase: Phase;
  t: number;
  tMax: number;
  /** per-instruction distance (null before the scene exists) */
  dists: number[] | null;
  ms: number;
  error?: string;
}

export function emptyPanel(): PanelState {
  return { phase: "loading", t: 0, tMax: 0, dists: null, ms: 0 };
}

export function badgeText(p: PanelState, paused: boolean): string {
  switch (p.phase) {
    case "loading": return UI.loadingModel;
    case "ready": return UI.ready;
    case "running": return paused ? UI.paused : UI.running;
    case "success": return UI.succeeded(p.t);
    case "timeout": return UI.timedOut;
    case "error": return UI.failed;
  }
}

export default function ScenePanel({
  label, panel, paused, canvasRef, progress, onRetry,
}: {
  /** accessible name of the scene (task + instruction) */
  label: string;
  panel: PanelState;
  paused: boolean;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  /** model-loading progress 0..1 with file counts (null when idle) */
  progress: { frac: number; done: number; total: number } | null;
  onRetry: () => void;
}) {
  const badge = badgeText(panel, paused);
  const tfrac = panel.tMax > 0 ? Math.min(1, panel.t / panel.tMax) : 0;
  const tone = panel.phase === "success" ? styles.toneOk
    : panel.phase === "timeout" ? styles.toneWarn
    : panel.phase === "error" ? styles.toneErr : styles.toneInfo;
  const d = panel.dists;
  return (
    <figure className={styles.panel}>
      <canvas ref={canvasRef} width={HI} height={HI} className={styles.canvas}
        role="img" aria-label={`${label}: ${badge}`} />
      <div className={styles.status}>
        <span className={`${styles.badge} ${tone}`} role="status"
          aria-live="polite">{badge}</span>
        <span className={styles.mono}>
          {d !== null && (<>{UI.distance}: {d.length > 1 ? UI.distances(d)
            : `${d[0].toFixed(1)} u`}</>)}
        </span>
      </div>
      {panel.phase === "loading" && progress && (
        <div className={styles.loadWrap}>
          <div className={styles.bar} role="progressbar"
            aria-label={UI.loadingFiles(progress.done, progress.total)}
            aria-valuemin={0} aria-valuemax={100}
            aria-valuenow={Math.round(progress.frac * 100)}>
            <div className={styles.barFill}
              style={{ width: `${progress.frac * 100}%` }} />
          </div>
          <span className={styles.small}>
            {UI.loadingFiles(progress.done, progress.total)}{" "}
            {Math.round(progress.frac * 100)}%
          </span>
        </div>
      )}
      <div className={styles.timeRow}>
        <div className={styles.bar} role="progressbar"
          aria-label={UI.timeBar} aria-valuemin={0}
          aria-valuemax={panel.tMax || 1} aria-valuenow={panel.t}>
          <div className={styles.barFill}
            style={{ width: `${tfrac * 100}%` }} />
        </div>
        <span className={`${styles.small} ${styles.mono}`}>
          {panel.tMax > 0 ? UI.timeText(panel.t, panel.tMax) : " "}
        </span>
      </div>
      {panel.phase === "error" && (
        <div className={styles.errorBox} role="alert">
          <p>{UI.loadError}: {panel.error}</p>
          <button type="button" className={styles.btn} onClick={onRetry}>
            {UI.retry}
          </button>
        </div>
      )}
    </figure>
  );
}
