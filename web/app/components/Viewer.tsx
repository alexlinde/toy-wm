"use client";

/**
 * toy-wm policy viewer: one instruction model, one scene. Scenes,
 * rendering AND physics are bit-exact contracts with the Python lab
 * (owned engine, PCG32 seeds); see content.ts for all copy.
 *
 * Concurrency rule: onnxruntime-web wasm sessions must not run
 * concurrently, so ONE loop advances the episode, and a new scene waits
 * for the previous loop to finish before it touches the runner.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { Episode } from "../../lib/episode";
import {
  Manifest, PolicyRunner, progressSessionFactory,
} from "../../lib/policy";
import { HI } from "../../lib/raster";
import { Goal4, Pair, isHeldoutPair } from "../../lib/scenes4";
import {
  EXAMPLE, INSTR, SITE, UI, instructionSentence, taskCopy,
} from "../content";
import {
  Cfg, DEFAULT_CFG, TaskId, activePairs, cfgFromQuery, editDouble, isGoal4,
  makeScene, queryFromCfg, sameCfg,
} from "../tasks";
import Details from "./Details";
import Legend from "./Legend";
import ScenePanel, { PanelState, emptyPanel } from "./ScenePanel";
import Segmented from "./Segmented";
import TaskPicker from "./TaskPicker";
import styles from "./viewer.module.css";

const STEP_MS = 100;

interface Progress { frac: number; done: number; total: number }

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** Object + destination pickers for one instruction row. */
function PairPicker({ name, legends, pair, onObj, onGoal }: {
  name: string;
  legends: { obj: string; goal: string };
  pair: Pair;
  onObj: (o: number) => void;
  onGoal: (g: Goal4) => void;
}) {
  return (
    <>
      <Segmented legend={legends.obj} name={`${name}obj`}
        value={String(pair[0])}
        options={INSTR.objects.map((o) => ({ value: o.value, label: o.label }))}
        onChange={(v) => onObj(Number(v))} />
      <Segmented legend={legends.goal} name={`${name}goal`} value={pair[1]}
        options={INSTR.goals.map((g) => ({ value: g.value, label: g.label }))}
        onChange={(v) => isGoal4(v) && onGoal(v)} />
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
  const [nmUnavailable, setNmUnavailable] = useState(false);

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
    const rgb = ep.render256();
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
          patchPanel({ phase: "running", t: 0, dists: ep.status.dists,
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
            t: st.t, dists: st.dists, ms: performance.now() - t0,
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
        let m = manifestRef.current;
        if (!m) {
          setPanel(emptyPanel());
          m = await runner.loadManifest("/model");
          manifestRef.current = m;
          setManifest(m);
          if (stale()) return;
        }
        if (!runner.isLoaded()) {
          setPanel(emptyPanel());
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

        const made = await makeScene(c);
        if (stale()) return;
        setNmUnavailable(made.nearMissUnavailable);
        const ep = new Episode(made.scene);
        episodeRef.current = ep;
        runner.reset();
        setPanel({ ...emptyPanel(), phase: "running", tMax: ep.maxSteps,
                   dists: ep.status.dists });
        await sleep(0); // let React mount the canvas
        paint(ep);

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
  const switchTask = (task: string) => {
    if (task !== cfg.task) setCfg({ ...cfg, task: task as TaskId });
  };
  const nudge = () => {
    if (episodeRef.current === null) return;
    // random signed 4-7 u
    pendingNudgeRef.current = (Math.random() < 0.5 ? -1 : 1)
      * (4 + 3 * Math.random());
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

  const two = cfg.task === "commanded2";
  const pairs = activePairs(cfg);
  const heldout = pairs.some(isHeldoutPair);
  const sentence = instructionSentence(pairs);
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

      <TaskPicker task={cfg.task} onChange={switchTask} />

      <div className={styles.goal}>
        <span className={styles.goalLabel}>Goal</span>
        <p className={styles.goalText}>{sentence}</p>
        {heldout && (
          <p className={styles.heldout} title={INSTR.heldoutHint}>
            {INSTR.heldout}</p>)}
        <p className={styles.small}>{INSTR.tokensLine}</p>
        {isExample && EXAMPLE.task === cfg.task && (
          <p className={styles.exampleNote}>{EXAMPLE.note}</p>)}
      </div>

      {two ? (
        <div className={styles.instrRows}>
          {cfg.double.map((p, k) => (
            <div key={k} className={styles.instr}>
              <PairPicker name={`p${k}`} pair={p}
                legends={INSTR.rowLegends[k]}
                onObj={(o) => setCfg({ ...cfg,
                  double: editDouble(cfg.double, k, { obj: o }) })}
                onGoal={(g) => setCfg({ ...cfg,
                  double: editDouble(cfg.double, k, { goal: g }) })} />
            </div>
          ))}
          <p className={styles.small}>{INSTR.twoRule}</p>
        </div>
      ) : (
        <div className={styles.instr}>
          <PairPicker name="p" pair={cfg.single}
            legends={{ obj: INSTR.objLegend, goal: INSTR.goalLegend }}
            onObj={(o) => setCfg({ ...cfg, single: [o, cfg.single[1]] })}
            onGoal={(g) => setCfg({ ...cfg, single: [cfg.single[0], g] })} />
          <div className={styles.field}>
            <label className={styles.check}>
              <input type="checkbox" checked={cfg.nearMiss}
                onChange={(e) => setCfg({ ...cfg,
                                          nearMiss: e.target.checked })} />
              {INSTR.nearMiss}
            </label>
            <span className={styles.small}>
              {cfg.nearMiss && nmUnavailable
                ? INSTR.nearMissNone : INSTR.nearMissHint}
            </span>
          </div>
        </div>
      )}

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

      <p id="nudge-hint" className={styles.small}>{UI.nudgeHint}</p>

      <div className={styles.panels}>
        <ScenePanel label={`${taskCopy(cfg.task).name}: ${sentence}`}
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

      <Details task={cfg.task} manifest={manifest} panel={panel} />
    </main>
  );
}
