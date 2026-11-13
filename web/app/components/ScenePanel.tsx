"use client";

import { RefObject } from "react";
import { ManifestModel, RLDecision } from "../../lib/policy";
import { HI } from "../../lib/raster";
import { UI, armCopy, taskCopy } from "../content";
import styles from "./viewer.module.css";

export type Phase =
  | "loading" | "ready" | "running" | "success" | "timeout" | "error";

export interface PanelState {
  arm: string;
  phase: Phase;
  t: number;
  tMax: number;
  dist: number | null;
  ms: number;
  decision: RLDecision | null;
  error?: string;
}

export function emptyPanel(arm: string): PanelState {
  return { arm, phase: "loading", t: 0, tMax: 0, dist: null, ms: 0,
           decision: null };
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

const clamp01 = (x: number) => Math.max(0, Math.min(1, x));

export default function ScenePanel({
  task, panel, info, paused, canvasRef, progress, onRetry, showArmTitle,
}: {
  task: string;
  panel: PanelState;
  info: ManifestModel | undefined;
  paused: boolean;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  /** model-loading progress 0..1 with file counts (null when idle) */
  progress: { frac: number; done: number; total: number } | null;
  onRetry: () => void;
  showArmTitle: boolean;
}) {
  const tc = taskCopy(task);
  const ac = armCopy(panel.arm);
  const badge = badgeText(panel, paused);
  const isRL = info?.kind === "rl";
  const d = panel.decision;
  const q = d ? clamp01(d.q) : 0;
  const tfrac = panel.tMax > 0 ? Math.min(1, panel.t / panel.tMax) : 0;
  const tone = panel.phase === "success" ? styles.toneOk
    : panel.phase === "timeout" ? styles.toneWarn
    : panel.phase === "error" ? styles.toneErr : styles.toneInfo;
  return (
    <figure className={styles.panel}>
      {showArmTitle && (
        <figcaption className={styles.panelTitle}>{ac.label}</figcaption>
      )}
      <canvas ref={canvasRef} width={HI} height={HI} className={styles.canvas}
        role="img"
        aria-label={`${tc.name}, ${ac.label}: ${badge}`} />
      <div className={styles.status}>
        <span className={`${styles.badge} ${tone}`} role="status"
          aria-live="polite">{badge}</span>
        <span className={styles.mono}>
          {panel.dist !== null && (
            <>{UI.distance}: {panel.dist.toFixed(1)} u</>
          )}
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
          {panel.tMax > 0 ? UI.timeText(panel.t, panel.tMax) : " "}
        </span>
      </div>
      {isRL && (
        <div className={styles.critic}>
          <div className={styles.criticHead}>
            <span id={`critic-${panel.arm}`}>{UI.criticLabel}</span>
            <span className={styles.mono}>
              {d ? q.toFixed(2) : "–"}
            </span>
          </div>
          <div className={`${styles.bar} ${styles.barCritic}`}
            role="meter" aria-labelledby={`critic-${panel.arm}`}
            aria-valuemin={0} aria-valuemax={1} aria-valuenow={q}
            title={UI.criticHint}>
            <div className={styles.barFill}
              style={{ width: `${q * 100}%` }} />
          </div>
          <p className={styles.small}>
            {d ? (d.fromEdit ? UI.edited : UI.unedited) : UI.criticWaiting}
          </p>
        </div>
      )}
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
