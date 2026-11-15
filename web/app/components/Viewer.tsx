"use client";

/**
 * toy-wm policy viewer: one instruction model, one scene, one task
 * ("Follow an instruction"). Scenes, rendering AND physics are bit-exact
 * contracts with the Python lab (owned engine, PCG32 seeds); see
 * content.ts for all copy and tasks.ts for the URL format.
 *
 * Concurrency rule: onnxruntime-web wasm sessions must not run
 * concurrently, so ONE loop advances the episode, and a new scene waits
 * for the previous loop to finish before it touches the runner.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { Episode, NUDGE_MAX, NUDGE_MIN } from "../../lib/episode";
import {
  Manifest, PolicyRunner, progressSessionFactory,
} from "../../lib/policy";
import { HI } from "../../lib/raster";
import { OBJ_COLOR_NAMES, Task4 } from "../../lib/scenes4";
import {
  EXAMPLE, INSTR, SITE, TASK, UI, instructionSentence,
} from "../content";
import {
  Cfg, DEFAULT_CFG, DEST_URL_NAMES, MadeScene, PEDESTAL, cfgFromQuery,
  destChoices, makeScene, namesOf, queryFromCfg, sameCfg,
} from "../tasks";
import Details from "./Details";
import Legend from "./Legend";
import ScenePanel, { PanelState, emptyPanel } from "./ScenePanel";
import Segmented from "./Segmented";
import styles from "./viewer.module.css";

const STEP_MS = 100;

interface Progress { frac: number; done: number; total: number }

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** Object + destination pickers, offering only what this scene contains:
 * its two objects, its two tiles and the pedestal (left to right). */
function InstructionPicker({ scene, onObj, onDest }: {
  scene: Task4;
  onObj: (name: string) => void;
  onDest: (name: string) => void;
}) {
  const cur = namesOf(scene);
  return (
    <>
      <Segmented legend={INSTR.objLegend} name="obj" value={cur.obj}
        options={scene.objects.map((o) => {
          const name = OBJ_COLOR_NAMES[o.colorIdx];
          return { value: name, label: INSTR.objLabel(name, o.shape) };
        })}
        onChange={onObj} />
      <Segmented legend={INSTR.goalLegend} name="dest" value={cur.dest}
        options={destChoices(scene).map((d) => {
          const name = DEST_URL_NAMES[d];
          return { value: name, label: name === PEDESTAL ? INSTR.pedLabel
            : INSTR.tileLabel(name) };
        })}
        onChange={onDest} />
    </>
  );
}

export default function Viewer() {
  const runnerRef = useRef<PolicyRunner | null>(null);
  const manifestRef = useRef<Manifest | null>(null);
  const episodeRef = useRef<Episode | null>(null);
  const genRef = useRef(0);
  const chainRef = useRef<Promise<void>>(Promise.resolve());
  const pausedRef = useRef(false);
  const loopActiveRef = useRef(false);
  const pendingNudgeRef = useRef<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [hydrated, setHydrated] = useState(false);
  const [cfg, setCfg] = useState<Cfg>(DEFAULT_CFG);
  const [seedInput, setSeedInput] = useState(DEFAULT_CFG.seed);
  const [epoch, setEpoch] = useState(0);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [panel, setPanel] = useState<PanelState>(emptyPanel());
  const [paused, setPaused] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [made, setMade] = useState<MadeScene | null>(null);

  const getRunner = useCallback(() => {
    if (!runnerRef.current) runnerRef.current = new PolicyRunner();
    return runnerRef.current;
  }, []);

  // first load: query string
  useEffect(() => {
    const c = cfgFromQuery(new URLSearchParams(window.location.search));
    setCfg(c);
    setSeedInput(c.seed);
    setHydrated(true);
  }, []);

  const paint = useCallback((ep: Episode) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const rgb = ep.renderHi();
    const img = ctx.createImageData(HI, HI);
    for (let k = 0; k < HI * HI; k++) {
      img.data[k * 4] = rgb[k * 3];
      img.data[k * 4 + 1] = rgb[k * 3 + 1];
      img.data[k * 4 + 2] = rgb[k * 3 + 2];
      img.data[k * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, []);

  const patchPanel = useCallback((patch: Partial<PanelState>) => {
    setPanel((p) => ({ ...p, ...patch }));
  }, []);

  /** The episode loop: one control step per iteration. A pending nudge is
   * applied between steps and the policy restarts fresh. */
  const runLoop = useCallback(async (gen: number) => {
    const stale = () => gen !== genRef.current;
    const ep = episodeRef.current;
    const runner = getRunner();
    if (loopActiveRef.current || ep === null) return;
    loopActiveRef.current = true;
    try {
      for (;;) {
        if (stale()) return;
        const dx = pendingNudgeRef.current;
        if (dx !== null) {
          pendingNudgeRef.current = null;
          ep.nudge(dx);
          runner.reset();
          pausedRef.current = false;
          setPaused(false);
          paint(ep);
          patchPanel({ phase: "running", t: 0, dist: ep.status.dist,
                       ms: 0 });
        }
        if (pausedRef.current) { await sleep(100); continue; }
        const t0 = performance.now();
        if (!ep.status.done) {
          const st = await ep.tick(runner);
          if (stale()) return;
          paint(ep);
          patchPanel({
            phase: st.done ? (st.success ? "success" : "timeout")
              : "running",
            t: st.t, dist: st.dist, ms: performance.now() - t0,
          });
        }
        if (ep.status.done && pendingNudgeRef.current === null) return;
        await sleep(Math.max(0, STEP_MS - (performance.now() - t0)));
      }
    } finally {
      loopActiveRef.current = false;
    }
  }, [getRunner, paint, patchPanel]);

  const begin = useCallback((gen: number, c: Cfg) => {
    const prev = chainRef.current;
    const stale = () => gen !== genRef.current;
    chainRef.current = (async () => {
      await prev;
      if (stale()) return;
      const runner = getRunner();
      try {
        setProgress(null);
        setPaused(false);
        pausedRef.current = false;
        // the scene first (fast, no model needed): pickers and the first
        // frame appear while the model loads
        const ms = await makeScene(c);
        if (stale()) return;
        setMade(ms);
        const ep = new Episode(ms.scene);
        episodeRef.current = ep;
        setPanel({ ...emptyPanel(), tMax: ep.maxSteps,
                   dist: ep.status.dist });
        await sleep(0); // let React mount the canvas
        paint(ep);

        let m = manifestRef.current;
        if (!m) {
          m = await runner.loadManifest("/model");
          manifestRef.current = m;
          setManifest(m);
          if (stale()) return;
        }
        if (!runner.isLoaded()) {
          const files = [m.cond_file, m.eps_file];
          const seen: Record<string, { loaded: number; total: number }> = {};
          runner.createSession = progressSessionFactory(
            (file, loaded, total) => {
              seen[file] = { loaded, total };
              if (stale()) return;
              let done = 0, frac = 0;
              for (const f of files) {
                const r = seen[f];
                if (!r) continue;
                if (r.total > 0) frac += Math.min(1, r.loaded / r.total);
                if (r.total > 0 && r.loaded >= r.total) done += 1;
              }
              setProgress({ frac: frac / files.length, done,
                            total: files.length });
            });
          setProgress({ frac: 0, done: 0, total: files.length });
          await runner.load();
          if (stale()) return;
          setProgress(null);
        }

        runner.reset();
        setPanel((p) => ({ ...p, phase: "running" }));

        await runLoop(gen);
      } catch (e) {
        if (stale()) return;
        const msg = e instanceof Error ? e.message : String(e);
        setProgress(null);
        setPanel((p) => ({ ...p, phase: "error", error: msg }));
      }
    })();
  }, [getRunner, paint, runLoop]);

  // (re)start whenever the scene changes: autoplay
  useEffect(() => {
    if (!hydrated) return;
    genRef.current += 1;
    pendingNudgeRef.current = null;
    episodeRef.current = null;
    begin(genRef.current, cfg);
  }, [hydrated, cfg, epoch, begin]);

  // stop the loop on unmount
  useEffect(() => () => { genRef.current += 1; }, []);

  // shareable URL
  useEffect(() => {
    if (!hydrated) return;
    try {
      window.history.replaceState(null, "", `?${queryFromCfg(cfg)}`);
    } catch { /* ignore */ }
  }, [hydrated, cfg]);

  const restart = () => setEpoch((e) => e + 1);
  const loadSeed = (s: string) => {
    const seed = s.trim();
    if (!seed) return;
    setSeedInput(seed);
    if (seed === cfg.seed) restart();
    else setCfg({ ...cfg, seed });
  };
  const newScene = () => {
    loadSeed(String(Math.floor(Math.random() * 1e9)));
  };
  /** A picker change: the other half of the instruction is pinned to
   * what the scene currently shows (so a fallback becomes the request). */
  const pick = (patch: { obj?: string; dest?: string }) => {
    const shown = made ? namesOf(made.scene)
      : { obj: cfg.obj, dest: cfg.dest };
    setCfg({ ...cfg, obj: patch.obj ?? shown.obj,
             dest: patch.dest ?? shown.dest });
  };
  const nudge = () => {
    if (episodeRef.current === null) return;
    // random signed NUDGE_MIN..NUDGE_MAX u (beyond the finish tolerance)
    pendingNudgeRef.current = (Math.random() < 0.5 ? -1 : 1)
      * (NUDGE_MIN + (NUDGE_MAX - NUDGE_MIN) * Math.random());
    if (loopActiveRef.current) return;
    const gen = genRef.current;
    const prev = chainRef.current;
    chainRef.current = (async () => {
      await prev;
      if (gen !== genRef.current) return;
      await runLoop(gen);
    })();
  };
  const togglePause = () => {
    pausedRef.current = !pausedRef.current;
    setPaused(pausedRef.current);
  };

  const scene = made?.scene ?? null;
  const shown = scene ? namesOf(scene) : null;
  const destText = (d: string) => d === PEDESTAL ? INSTR.pedLabel
    : INSTR.tileLabel(d);
  const sentence = shown
    ? instructionSentence(shown.obj, destText(shown.dest)) : "…";
  const canNudge = episodeRef.current !== null
    && (panel.phase === "running" || panel.phase === "success"
        || panel.phase === "timeout");
  const done = panel.phase === "success" || panel.phase === "timeout";
  const isExample = sameCfg(cfg, DEFAULT_CFG);

  return (
    <main className={styles.page}>
      <header>
        <h1 className={styles.h1}>{SITE.heading}</h1>
        <p className={styles.lede}>{SITE.intro}</p>
      </header>

      <div className={styles.goal}>
        <span className={styles.goalLabel}>
          Goal · {TASK.name}</span>
        <p className={styles.goalText}>{sentence}</p>
        {scene?.heldout && (
          <p className={styles.heldout} title={INSTR.heldoutHint}>
            {INSTR.heldout}</p>)}
        {made && shown && made.missingObj !== null && (
          <p className={styles.notice} role="status">
            {INSTR.missingObj(made.missingObj, shown.obj)}</p>)}
        {made && shown && made.missingDest !== null && (
          <p className={styles.notice} role="status">
            {INSTR.missingDest(made.missingDest, destText(shown.dest))}</p>)}
        <p className={styles.small}>{INSTR.tokensLine}</p>
        {isExample && (
          <p className={styles.exampleNote}>{EXAMPLE.note}</p>)}
      </div>

      <div className={styles.instr}>
        {scene && (
          <InstructionPicker scene={scene}
            onObj={(o) => pick({ obj: o })}
            onDest={(d) => pick({ dest: d })} />)}
        <div className={styles.field}>
          <label className={styles.check}>
            <input type="checkbox" checked={cfg.nearMiss}
              onChange={(e) => setCfg({ ...cfg,
                                        nearMiss: e.target.checked })} />
            {INSTR.nearMiss}
          </label>
          <span className={styles.small}>
            {cfg.nearMiss && made?.nearMissUnavailable
              ? INSTR.nearMissNone : INSTR.nearMissHint}
          </span>
        </div>
      </div>

      <div className={styles.controls}>
        <button type="button" className={`${styles.btn} ${styles.btnPrimary}`}
          onClick={newScene}>{UI.newScene}</button>
        <button type="button" className={styles.btn} onClick={restart}>
          {UI.replay}</button>
        <button type="button" className={styles.btn} onClick={togglePause}
          disabled={done || panel.phase !== "running"}>
          {paused ? UI.resume : UI.pause}</button>
        <button type="button" className={styles.btn} onClick={nudge}
          disabled={!canNudge} aria-describedby="nudge-hint">
          {UI.nudge}</button>
      </div>

      <p id="nudge-hint" className={styles.small}>
        {UI.nudgeHint(NUDGE_MIN, NUDGE_MAX)}</p>

      <div className={styles.panels}>
        <ScenePanel label={`${TASK.name}: ${sentence}`}
          panel={panel} paused={paused} canvasRef={canvasRef}
          progress={progress} onRetry={restart} />
      </div>
      <Legend />

      <details className={styles.disclosure}>
        <summary>{UI.advanced}</summary>
        <div className={styles.disclosureBody}>
          <form className={styles.field}
            onSubmit={(e) => { e.preventDefault(); loadSeed(seedInput); }}>
            <label htmlFor="seed">{UI.seed}</label>
            <div className={styles.row}>
              <input id="seed" className={`${styles.input} ${styles.mono}`}
                value={seedInput} spellCheck={false} autoComplete="off"
                onChange={(e) => setSeedInput(e.target.value)} />
              <button type="submit" className={styles.btn}>{UI.load}</button>
            </div>
            <span className={styles.small}>{UI.seedHint}</span>
          </form>
        </div>
      </details>

      <Details manifest={manifest} panel={panel} />
    </main>
  );
}
