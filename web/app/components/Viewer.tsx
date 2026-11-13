"use client";

/**
 * toy-wm policy viewer. One scene, one or two policies in lockstep.
 * Scenes, rendering AND physics are bit-exact contracts with the Python
 * lab (owned engine, PCG32 seeds); see content.ts for all copy.
 *
 * Concurrency rule: onnxruntime-web wasm sessions must not run
 * concurrently, so ONE loop advances the panels sequentially (panel 0
 * then panel 1, one control step each per iteration), and a new scene
 * waits for the previous loop to finish before it touches the runners.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { Episode } from "../../lib/episode";
import {
  Manifest, PolicyRunner, SessionCache, progressSessionFactory,
} from "../../lib/policy";
import { HI } from "../../lib/raster";
import {
  EXAMPLE, SITE, TASK_ORDER, TF2_LAB_WINS, TF2_SUITE_PREFIX, UI, armCopy, taskCopy,
} from "../content";
import { bandsFor, defaultBand, makeScene, seedPathFor } from "../tasks";
import Details from "./Details";
import Legend from "./Legend";
import ScenePanel, { PanelState, emptyPanel } from "./ScenePanel";
import Segmented from "./Segmented";
import TaskPicker from "./TaskPicker";
import styles from "./viewer.module.css";

type Mode = "compare" | "single";
const DEFAULT_TASK = "push_push";
const DEFAULT_SEED = EXAMPLE.seed;
const STEP_MS = 100;

interface Cfg {
  task: string;
  seed: string;
  band: string;
  mode: Mode;
  /** single-view policy arm id (null = the task's RL arm) */
  policy: string | null;
}

interface Progress { frac: number; done: number; total: number }

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

function readUrl(): Cfg {
  const q = new URLSearchParams(window.location.search);
  const task = TASK_ORDER.includes(q.get("task") ?? "")
    ? (q.get("task") as string) : DEFAULT_TASK;
  const b = q.get("band") ?? "";
  const band = bandsFor(task).includes(b) ? b : defaultBand(task);
  const policy = q.get("policy");
  const wide = window.matchMedia("(min-width: 900px)").matches;
  return {
    task, band, seed: q.get("seed") || DEFAULT_SEED, policy,
    mode: policy ? "single" : wide ? "compare" : "single",
  };
}

export default function Viewer() {
  const cacheRef = useRef<SessionCache | null>(null);
  const runnersRef = useRef<PolicyRunner[] | null>(null);
  const manifestRef = useRef<Manifest | null>(null);
  const episodesRef = useRef<Episode[]>([]);
  const genRef = useRef(0);
  const chainRef = useRef<Promise<void>>(Promise.resolve());
  const pausedRef = useRef(false);
  const fastRef = useRef(true);
  const fetchedRef = useRef<Record<string, { loaded: number; total: number }>>(
    {});
  const c0 = useRef<HTMLCanvasElement>(null);
  const c1 = useRef<HTMLCanvasElement>(null);

  const [hydrated, setHydrated] = useState(false);
  const [cfg, setCfg] = useState<Cfg>({
    task: DEFAULT_TASK, seed: DEFAULT_SEED, band: defaultBand(DEFAULT_TASK),
    mode: "single", policy: null,
  });
  const [seedInput, setSeedInput] = useState(DEFAULT_SEED);
  const [epoch, setEpoch] = useState(0);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [panels, setPanels] = useState<PanelState[]>([emptyPanel("")]);
  const [paused, setPaused] = useState(false);
  const [fast, setFast] = useState(true);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [error, setError] = useState<string | null>(null);

  const getRunners = useCallback(() => {
    if (!runnersRef.current) {
      const cache = new SessionCache();
      cacheRef.current = cache;
      runnersRef.current = [new PolicyRunner(cache), new PolicyRunner(cache)];
    }
    return runnersRef.current;
  }, []);

  // first load: query string + screen width
  useEffect(() => {
    const c = readUrl();
    setCfg(c);
    setSeedInput(c.seed);
    setHydrated(true);
  }, []);

  const paint = useCallback((i: number, ep: Episode) => {
    const canvas = (i === 0 ? c0 : c1).current;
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

  const patchPanel = useCallback((i: number, patch: Partial<PanelState>) => {
    setPanels((prev) => prev.map((p, j) => j === i ? { ...p, ...patch } : p));
  }, []);

  const begin = useCallback((gen: number, c: Cfg) => {
    const prev = chainRef.current;
    const stale = () => gen !== genRef.current;
    chainRef.current = (async () => {
      await prev;
      if (stale()) return;
      const runners = getRunners();
      let armIds: string[] = [];
      try {
        setError(null);
        setProgress(null);
        let m = manifestRef.current;
        if (!m) {
          setPanels([emptyPanel("")]);
          m = await runners[0].loadManifest("/model");
          runners[1].useManifest(m, "/model");
          manifestRef.current = m;
          setManifest(m);
          if (stale()) return;
        }
        const list = m.r6_tasks?.[c.task]?.length
          ? m.r6_tasks[c.task] : Object.keys(m.models);
        const single = c.policy && list.includes(c.policy)
          ? c.policy : list[list.length - 1];
        armIds = c.mode === "compare" && list.length > 1
          ? [list[0], list[list.length - 1]] : [single];
        setPanels(armIds.map(emptyPanel));
        setPaused(false);
        pausedRef.current = false;
        await sleep(0); // let React mount the canvases

        // model files this view still needs (real byte progress)
        const need = new Set<string>();
        for (const a of armIds) {
          const s = m.models[a];
          for (const f of [s.cond_file, s.eps_file, s.score_file]) {
            if (f && !(f in fetchedRef.current)) need.add(f);
          }
        }
        const nFiles = need.size;
        const factory = progressSessionFactory((file, loaded, total) => {
          fetchedRef.current[file] = { loaded, total };
          if (stale() || nFiles === 0) return;
          let done = 0, frac = 0;
          need.forEach((f) => {
            const r = fetchedRef.current[f];
            if (!r) return;
            const fr = r.total > 0 ? Math.min(1, r.loaded / r.total) : 0;
            if (r.total > 0 && r.loaded >= r.total) done += 1;
            frac += fr;
          });
          setProgress({ frac: frac / nFiles, done, total: nFiles });
        });
        if (nFiles > 0) setProgress({ frac: 0, done: 0, total: nFiles });
        runners.forEach((r) => { r.createSession = factory; });
        for (let i = 0; i < armIds.length; i++) {
          if (!runners[i].isLoaded(armIds[i])) {
            await runners[i].loadArm(armIds[i]);
          }
          if (stale()) return;
        }
        setProgress(null);
        armIds.forEach((a, i) => {
          runners[i].setArm(a);
          runners[i].ddimSteps = fastRef.current ? 10 : 0;
        });

        const scene = await makeScene(
          c.task, seedPathFor(c.seed, c.band, c.task), c.band);
        if (stale()) return;
        const eps = armIds.map(() => new Episode(scene));
        episodesRef.current = eps;
        runners.forEach((r) => r.reset());
        setPanels(armIds.map((a, i) => ({
          ...emptyPanel(a), phase: "running", tMax: eps[i].maxSteps,
          dist: eps[i].status.dist,
        })));
        await sleep(0);
        eps.forEach((ep, i) => paint(i, ep));

        // lockstep loop: one control step per policy per iteration,
        // awaited sequentially (wasm sessions must not run concurrently)
        for (;;) {
          if (stale()) return;
          if (pausedRef.current) { await sleep(100); continue; }
          const t0 = performance.now();
          for (let i = 0; i < eps.length; i++) {
            if (eps[i].status.done) continue;
            const t1 = performance.now();
            const st = await eps[i].tick(runners[i]);
            if (stale()) return;
            paint(i, eps[i]);
            const d = runners[i].lastDecision;
            patchPanel(i, {
              phase: st.done ? (st.success ? "success" : "timeout")
                : "running",
              t: st.t, dist: st.dist, ms: performance.now() - t1,
              ...(d ? { decision: { ...d } } : {}),
            });
          }
          if (eps.every((ep) => ep.status.done)) return;
          await sleep(Math.max(0, STEP_MS - (performance.now() - t0)));
        }
      } catch (e) {
        if (stale()) return;
        const msg = e instanceof Error ? e.message : String(e);
        setProgress(null);
        setError(msg);
        setPanels((prevP) => (prevP.length ? prevP : [emptyPanel("")])
          .map((p) => ({ ...p, phase: "error", error: msg })));
      }
    })();
  }, [getRunners, paint, patchPanel]);

  // (re)start whenever the scene or the view changes: autoplay
  useEffect(() => {
    if (!hydrated) return;
    genRef.current += 1;
    begin(genRef.current, cfg);
  }, [hydrated, cfg, epoch, begin]);

  // stop the loop on unmount
  useEffect(() => () => { genRef.current += 1; }, []);

  // shareable URL
  useEffect(() => {
    if (!hydrated) return;
    const q = new URLSearchParams();
    q.set("task", cfg.task);
    q.set("seed", cfg.seed);
    q.set("band", cfg.band);
    if (cfg.mode === "single") {
      const list = manifest?.r6_tasks?.[cfg.task] ?? [];
      const pol = cfg.policy && list.includes(cfg.policy) ? cfg.policy
        : list[list.length - 1];
      if (pol) q.set("policy", pol);
    }
    try {
      window.history.replaceState(null, "", `?${q.toString()}`);
    } catch { /* ignore */ }
  }, [hydrated, cfg, manifest]);

  const taskArms = manifest?.r6_tasks?.[cfg.task] ?? [];
  const armLast = taskArms[taskArms.length - 1];
  const singleArm = cfg.policy && taskArms.includes(cfg.policy)
    ? cfg.policy : armLast;

  const restart = () => setEpoch((e) => e + 1);
  const loadSeed = (s: string) => {
    const seed = s.trim();
    if (!seed) return;
    setSeedInput(seed);
    if (seed === cfg.seed) restart();
    else setCfg({ ...cfg, seed });
  };
  const newScene = () => {
    // TF2 suite paths and numeric seeds alike: always a fresh numeric seed
    loadSeed(String(Math.floor(Math.random() * 1e9)));
  };
  const switchTask = (task: string) => {
    if (task === cfg.task) return;
    const next = manifest?.r6_tasks?.[task] ?? [];
    const idx = Math.max(0, taskArms.indexOf(singleArm));
    const seed = cfg.seed.includes("/") ? String(Math.floor(Math.random() * 1e9))
      : cfg.seed;
    setSeedInput(seed);
    setCfg({
      ...cfg, task, seed, band: defaultBand(task),
      policy: cfg.mode === "single" && cfg.policy
        ? (next[idx] ?? null) : null,
    });
  };
  const setView = (v: string) => {
    if (v === "compare") setCfg({ ...cfg, mode: "compare" });
    else setCfg({ ...cfg, mode: "single", policy: v });
  };
  const togglePause = () => {
    pausedRef.current = !pausedRef.current;
    setPaused(pausedRef.current);
  };

  const tc = taskCopy(cfg.task);
  const compare = panels.length === 2;
  const viewValue = cfg.mode === "compare" && taskArms.length > 1
    ? "compare" : singleArm ?? "";
  const viewOptions = taskArms.length > 1 ? [
    { value: "compare", label: UI.showCompare },
    ...taskArms.map((a) => ({ value: a, label: armCopy(a).label })),
  ] : [];
  const ddpmSelected = panels.some(
    (p) => manifest?.models[p.arm]?.kind === "ddpm");
  const allDone = panels.length > 0
    && panels.every((p) => p.phase === "success" || p.phase === "timeout");
  const bands = bandsFor(cfg.task);

  return (
    <main className={styles.page}>
      <header>
        <h1 className={styles.h1}>{SITE.heading}</h1>
        <p className={styles.lede}>{SITE.intro}</p>
      </header>

      <TaskPicker task={cfg.task} onChange={switchTask}
        tasks={manifest ? Object.keys(manifest.r6_tasks ?? {}).filter(
          (t) => TASK_ORDER.includes(t)).concat(
          Object.keys(manifest.r6_tasks ?? {}).filter(
            (t) => !TASK_ORDER.includes(t))) : TASK_ORDER} />

      <div className={styles.goal}>
        <span className={styles.goalLabel}>Goal</span>
        <p className={styles.goalText}>{tc.goal}</p>
        {cfg.task === EXAMPLE.task && cfg.seed === EXAMPLE.seed
          && cfg.band === EXAMPLE.band && (
          <p className={styles.exampleNote}>{EXAMPLE.note}</p>)}
        {cfg.task === "tf2_stack" && (
          <p className={styles.small}>{UI.tf2Short}</p>
        )}
      </div>

      <div className={styles.controls}>
        <button type="button" className={`${styles.btn} ${styles.btnPrimary}`}
          onClick={newScene}>{UI.newScene}</button>
        <button type="button" className={styles.btn} onClick={restart}>
          {UI.replay}</button>
        <button type="button" className={styles.btn} onClick={togglePause}
          disabled={allDone || panels.every((p) => p.phase !== "running")}>
          {paused ? UI.resume : UI.pause}</button>
        {viewOptions.length > 0 && (
          <Segmented legend={UI.show} name="view" value={viewValue}
            options={viewOptions} onChange={setView} />
        )}
      </div>

      <div className={compare ? `${styles.panels} ${styles.panelsTwo}`
                              : styles.panels}>
        {panels.map((p, i) => (
          <ScenePanel key={`${i}-${p.arm}`} task={cfg.task} panel={p}
            info={manifest?.models[p.arm]} paused={paused}
            canvasRef={i === 0 ? c0 : c1} progress={progress}
            onRetry={restart} showArmTitle={!!p.arm} />
        ))}
      </div>
      <Legend task={cfg.task} />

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
            <span className={styles.small}>
              {UI.seedHint}
              <code>{TF2_SUITE_PREFIX}{TF2_LAB_WINS[0]}</code>.
            </span>
          </form>
          <div className={styles.field}>
            <label htmlFor="band">{UI.band}</label>
            <select id="band" className={styles.input} value={cfg.band}
              disabled={bands.length < 2}
              onChange={(e) => setCfg({ ...cfg, band: e.target.value })}>
              {bands.map((b) => <option key={b} value={b}>{b}</option>)}
            </select>
            <span className={styles.small}>{tc.bandHint}</span>
          </div>
          {taskArms.length > 0 && (
            <div className={styles.field}>
              <label htmlFor="policy">{UI.policy}</label>
              <select id="policy" className={styles.input}
                value={singleArm ?? ""}
                onChange={(e) => setCfg({ ...cfg, mode: "single",
                                          policy: e.target.value })}>
                {taskArms.map((a) =>
                  <option key={a} value={a}>
                    {armCopy(a).label} ({a})</option>)}
              </select>
            </div>
          )}
          {ddpmSelected && (
            <div className={styles.field}>
              <label className={styles.check}>
                <input type="checkbox" checked={fast}
                  onChange={(e) => {
                    setFast(e.target.checked);
                    fastRef.current = e.target.checked;
                    (runnersRef.current ?? []).forEach((r) => {
                      r.ddimSteps = e.target.checked ? 10 : 0;
                    });
                  }} />
                {UI.fast}
              </label>
              {!fast && <span className={styles.warn}>{UI.ddpmWarn}</span>}
            </div>
          )}
          {cfg.task === "tf2_stack" && (
            <div className={styles.field}>
              <span id="chips-l">{UI.tf2Chips}</span>
              <div className={styles.chips} role="group"
                aria-labelledby="chips-l">
                {TF2_LAB_WINS.map((n) => (
                  <button key={n} type="button" className={styles.chip}
                    onClick={() => loadSeed(`${TF2_SUITE_PREFIX}${n}`)}>
                    {n}</button>
                ))}
              </div>
              <span className={styles.small}>{UI.tf2ChipsHint}</span>
            </div>
          )}
        </div>
      </details>

      <Details task={cfg.task} manifest={manifest} taskArms={taskArms}
        panels={panels} />
    </main>
  );
}
