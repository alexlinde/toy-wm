"use client";

import { CanvasHTMLAttributes, RefObject } from "react";
import { HI } from "../../lib/raster";
import { UI } from "../content";
import styles from "./viewer.module.css";

/** waiting: no text yet (or text that was not run); thinking: a
 * language-model call is in progress; declared: the language layer said
 * done (the lab rule verdict is shown separately); refused: it did not
 * start (or stopped) because it found nothing to act on; held / settling:
 * the user is dragging an object / it is falling into place; demo: the
 * user is driving the gripper (t counts the recorded steps). */
export type Phase =
  | "loading" | "waiting" | "thinking" | "running" | "declared"
  | "refused" | "timeout" | "answered" | "held" | "settling" | "demo"
  | "error";

export interface PanelState {
  phase: Phase;
  t: number;
  tMax: number;
  /** the current object's distance to its destination, u (null: none) */
  dist: number | null;
  ms: number;
  error?: string;
}

export function emptyPanel(): PanelState {
  return { phase: "loading", t: 0, tMax: 0, dist: null, ms: 0 };
}

export function badgeText(p: PanelState, paused: boolean): string {
  switch (p.phase) {
    case "loading": return UI.loadingModel;
    case "waiting": return UI.waiting;
    case "thinking": return paused ? UI.paused : UI.thinking;
    case "running": return paused ? UI.paused : UI.running;
    case "declared": return UI.declared(p.t);
    case "refused": return UI.refused;
    case "timeout": return UI.timedOut;
    case "answered": return UI.answered;
    case "held": return UI.held;
    case "settling": return UI.settling;
    case "demo": return UI.demonstrating;
    case "error": return UI.failed;
  }
}

export default function ScenePanel({
  label, help, panel, paused, wmLine, canvasRef, canvasProps, announce, progress,
  onRetry,
}: {
  /** accessible name of the scene (task + instruction) */
  label: string;
  /** accessible description of the scene: how to use it */
  help: string;
  panel: PanelState;
  paused: boolean;
  /** the world model's choice at the latest re-plan (null: nothing to say) */
  wmLine: string | null;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  /** the scene's pointer and keyboard handlers (dragging, or driving the
   * gripper) */
  canvasProps: CanvasHTMLAttributes<HTMLCanvasElement>;
  /** the latest change (pick-up, put-down, grip, demonstration), for
   * screen readers */
  announce: string;
  /** model-loading progress 0..1 with file counts (null when idle) */
  progress: { frac: number; done: number; total: number } | null;
  onRetry: () => void;
}) {
  const badge = badgeText(panel, paused);
  const tfrac = panel.tMax > 0 ? Math.min(1, panel.t / panel.tMax) : 0;
  const tone = panel.phase === "timeout" || panel.phase === "refused"
    ? styles.toneWarn
    : panel.phase === "error" ? styles.toneErr : styles.toneInfo;
  const d = panel.dist;
  return (
    <figure className={styles.panel}>
      <canvas ref={canvasRef} width={HI} height={HI} className={styles.canvas}
        role="application" aria-roledescription={UI.sceneRole}
        aria-label={`${label}: ${badge}`} aria-describedby="scene-help"
        tabIndex={0} {...canvasProps} />
      <p id="scene-help" className={styles.srOnly}>{help}</p>
      <p className={styles.srOnly} aria-live="polite">{announce}</p>
      <div className={styles.status}>
        <span className={`${styles.badge} ${tone}`} role="status"
          aria-live="polite">{badge}</span>
        <span className={styles.mono}>
          {d !== null && (<>{UI.distance}: {d.toFixed(1)} u</>)}
        </span>
      </div>
      {wmLine && <p className={`${styles.small} ${styles.mono}`}>{wmLine}</p>}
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
