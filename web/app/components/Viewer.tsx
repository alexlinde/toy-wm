"use client";

/**
 * toy-wm viewer: type an instruction or a question. System 2 (the
 * language layer, lib/lang.ts) grounds an instruction once and drives the
 * policy through the loop (lib/loop.ts, twin of toy_wm/lang/loop.py);
 * a question is answered from the current frame. Scenes, rendering AND
 * physics are bit-exact contracts with the Python lab (owned engine,
 * PCG32 seeds); see content.ts for all copy and tasks.ts for the URL.
 *
 * Concurrency rule: onnxruntime-web wasm sessions must not run
 * concurrently, so ONE chain runs everything that touches a runner (the
 * loop, a question), and a new run waits for the previous one to finish.
 */

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { NUDGE_MAX, NUDGE_MIN, World } from "../../lib/episode";
import {
  LangManifest, PEDESTAL, Pair, System2Runner, routeOf,
} from "../../lib/lang";
import {
  LoopOptions, LoopState, PolicyLow, RunnerSystem2, SystemLoop,
  tMaxForPairs, trackerForPairs,
} from "../../lib/loop";
import { Chip, exampleChips } from "../../lib/phrases";
import {
  Manifest, PolicyRunner, progressSessionFactory,
} from "../../lib/policy";
import { HI } from "../../lib/raster";
import { OBJ_COLOR_NAMES, TILE_COLOR_NAMES } from "../../lib/scenes4";
import { EXAMPLE, LANG, SITE, TASK, UI, pairText } from "../content";
import {
  Cfg, DEFAULT_CFG, MadeScene, cfgFromQuery, makeScene, queryFromCfg,
  sameCfg, wordsOf,
} from "../tasks";
import Details from "./Details";
import LangPanel, { LangView } from "./LangPanel";
import Legend from "./Legend";
import ScenePanel, { PanelState, Phase, emptyPanel } from "./ScenePanel";
import styles from "./viewer.module.css";

const STEP_MS = 100;

interface Progress { frac: number; done: number; total: number }

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** The language panel's view of a loop state. */
function viewOf(st: LoopState, words: string[], made: MadeScene,
                thinking: boolean, checkable: boolean,
                groundTrace: string[] | null): LangView {
  const checks = st.calls.filter((c) => c.kind === "done").map((c) => ({
    yes: c.answer.length === 1 && c.answer[0] === "yes",
    counted: !!c.counted }));
  const end = st.phase !== "ended" && st.phase !== "still"
    ? null
    : st.termination === "done" ? "done"
    : st.termination === "timeout" ? "timeout"
    : st.reason?.endsWith("_none") ? "none" : "malformed";
  let truth: LangView["truth"] = null;
  const against = made.truth ?? st.grounded;
  if (st.phase === "ended" && st.termination === "done") {
    truth = { delivered: checkable ? st.success : null,
              against: checkable ? against : null,
              fromWords: made.truth !== null, heldDuringRun: false };
  } else if (st.phase === "ended" && st.termination === "timeout") {
    const held = st.trackerFiredT >= 0;
    truth = { delivered: !checkable ? null : held ? null : false,
              against: checkable ? against : null,
              fromWords: made.truth !== null, heldDuringRun: held };
  }
  return { mode: "instruction", words, thinking,
           trace: groundTrace, grounded: st.grounded,
           current: st.pair, checks, end, answer: null, truth,
           meant: made.truth };
}

/** x of a destination word in a scene. */
function destX(made: MadeScene, dw: string): number {
  if (dw === PEDESTAL) return made.scene.pedX;
  const ti = (TILE_COLOR_NAMES as readonly string[]).indexOf(dw);
  return ti === made.scene.tileColors[0] ? made.scene.tileXa
    : made.scene.tileXb;
}

function slotOf(made: MadeScene, oc: string): number {
  const ci = (OBJ_COLOR_NAMES as readonly string[]).indexOf(oc);
  return made.scene.objects.findIndex((o) => o.colorIdx === ci);
}

export default function Viewer() {
  const policyRef = useRef<PolicyRunner | null>(null);
  const s2Ref = useRef<System2Runner | null>(null);
  const worldRef = useRef<World | null>(null);
  const loopRef = useRef<SystemLoop | null>(null);
  const madeRef = useRef<MadeScene | null>(null);
  const wordsRef = useRef<string[]>([]);
  /** the grounding call's trace (kept across a resume after a nudge) */
  const groundTraceRef = useRef<string[] | null>(null);
  const genRef = useRef(0);
  const chainRef = useRef<Promise<void>>(Promise.resolve());
  const pausedRef = useRef(false);
  const loopActiveRef = useRef(false);
  const pendingNudgeRef = useRef<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [hydrated, setHydrated] = useState(false);
  const [cfg, setCfg] = useState<Cfg>(DEFAULT_CFG);
  const [seedInput, setSeedInput] = useState(DEFAULT_CFG.seed);
  const [text, setText] = useState(DEFAULT_CFG.say ?? "");
  const [epoch, setEpoch] = useState(0);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [langManifest, setLangManifest] = useState<LangManifest | null>(null);
  const [panel, setPanel] = useState<PanelState>(emptyPanel());
  const [view, setView] = useState<LangView | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [paused, setPaused] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [made, setMade] = useState<MadeScene | null>(null);
  const [chips, setChips] = useState<Chip[]>([]);
  const [s2ms, setS2ms] = useState(0);

  const getPolicy = useCallback(() => {
    if (!policyRef.current) policyRef.current = new PolicyRunner();
    return policyRef.current;
  }, []);
  const getS2 = useCallback(() => {
    if (!s2Ref.current) s2Ref.current = new System2Runner();
    return s2Ref.current;
  }, []);

  // first load: query string
  useEffect(() => {
    const c = cfgFromQuery(new URLSearchParams(window.location.search));
    setCfg(c);
    setSeedInput(c.seed);
    setText(c.say ?? "");
    setHydrated(true);
  }, []);

  const paint = useCallback((w: World) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const rgb = w.renderHi();
    const img = ctx.createImageData(HI, HI);
    for (let k = 0; k < HI * HI; k++) {
      img.data[k * 4] = rgb[k * 3];
      img.data[k * 4 + 1] = rgb[k * 3 + 1];
      img.data[k * 4 + 2] = rgb[k * 3 + 2];
      img.data[k * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, []);

  /** distance of the pair's object to its destination, u */
  const distOf = useCallback((p: Pair | null): number | null => {
    const m = madeRef.current, w = worldRef.current;
    if (!p || !m || !w) return null;
    const i = slotOf(m, p[0]);
    if (i < 0) return null;
    return Math.abs(w.engine.bodies[i].x - destX(m, p[1]));
  }, []);

  const loopOptions = useCallback((m: MadeScene): LoopOptions => {
    const s2 = s2Ref.current as System2Runner;
    return {
      kDone: (s2.manifest as LangManifest).k_done,
      cadence: (s2.manifest as LangManifest).cadence,
      tMaxFor: (g) => tMaxForPairs(m.truth ?? g),
      makeTracker: (g) => m.truth ? trackerForPairs(m.scene, m.truth)
        : g ? trackerForPairs(m.scene, g) : null,
    };
  }, []);

  const newLoop = useCallback((words: string[] | null, grounded: Pair[] | null) => {
    const m = madeRef.current as MadeScene;
    const s2 = new RunnerSystem2(s2Ref.current as System2Runner);
    const loop = new SystemLoop(worldRef.current as World, {
      ask: async (kind, prompt, frame) => {
        const a = await s2.ask(kind, prompt, frame);
        setS2ms(s2.lastMs);
        return a;
      },
    }, new PolicyLow(getPolicy()), words, grounded, loopOptions(m));
    loopRef.current = loop;
    return loop;
  }, [getPolicy, loopOptions]);

  const showLoop = useCallback((loop: SystemLoop, thinking: boolean,
                                ms: number) => {
    const st = loop.state;
    const m = madeRef.current as MadeScene;
    const checkable = (m.truth ?? st.grounded) !== null
      && trackerForPairs(m.scene, (m.truth ?? st.grounded) as Pair[]) !== null;
    const g = st.calls.find((c) => c.kind === "grounding");
    if (g) groundTraceRef.current = g.trace;
    setView(viewOf(st, wordsRef.current, m, thinking, checkable,
                   groundTraceRef.current));
    const phase: Phase = thinking ? "thinking"
      : st.phase !== "ended" ? "running"
      : st.termination === "done" ? "declared"
      : st.termination === "timeout" ? "timeout" : "refused";
    setPanel((p) => ({ ...p, phase, t: st.t, tMax: st.tMax ?? p.tMax,
                       dist: distOf(st.pair ?? st.grounded?.[0] ?? null),
                       ms }));
  }, [distOf]);

  /** The loop driver: one loop step per iteration, paced to STEP_MS. A
   * pending nudge moves the current object and resumes from what-now. */
  const runLoop = useCallback(async (gen: number) => {
    const stale = () => gen !== genRef.current;
    if (loopActiveRef.current || loopRef.current === null) return;
    loopActiveRef.current = true;
    try {
      for (;;) {
        if (stale()) return;
        let loop = loopRef.current as SystemLoop;
        const dx = pendingNudgeRef.current;
        if (dx !== null) {
          pendingNudgeRef.current = null;
          const st = loop.state;
          const m = madeRef.current as MadeScene;
          const target = st.pair ?? st.grounded?.[0] ?? null;
          if (target && st.grounded) {
            const slot = slotOf(m, target[0]);
            if (slot >= 0) {
              (worldRef.current as World).nudgeObject(
                slot, destX(m, target[1]), dx);
            }
            loop = newLoop(null, st.grounded);
            pausedRef.current = false;
            setPaused(false);
            paint(worldRef.current as World);
          }
        }
        if (pausedRef.current) { await sleep(100); continue; }
        if (loop.ended) return;
        if (loop.nextStepAsks) showLoop(loop, true, 0);
        const t0 = performance.now();
        await loop.step();
        if (stale()) return;
        paint(loop.world);
        showLoop(loop, false, performance.now() - t0);
        if (loop.ended && pendingNudgeRef.current === null) return;
        await sleep(Math.max(0, STEP_MS - (performance.now() - t0)));
      }
    } finally {
      loopActiveRef.current = false;
    }
  }, [newLoop, paint, showLoop]);

  /** Load the graphs a run needs (once each), with byte progress. */
  const loadModels = useCallback(async (gen: number, policy: boolean) => {
    const stale = () => gen !== genRef.current;
    const s2 = getS2();
    const pr = getPolicy();
    const lm = s2.manifest as LangManifest;
    const files: string[] = [];
    if (!s2.isLoaded()) files.push(lm.vision_file, lm.decoder_file);
    if (policy) {
      let m = pr.loadedManifest;
      if (m === null) {
        m = await pr.loadManifest("/model");
        setManifest(m);
      }
      if (!pr.isLoaded()) files.push(m.cond_file, m.eps_file);
    }
    if (files.length === 0) return;
    const seen: Record<string, { loaded: number; total: number }> = {};
    const factory = progressSessionFactory((file, loaded, total) => {
      seen[file] = { loaded, total };
      if (stale()) return;
      let done = 0, frac = 0;
      for (const f of files) {
        const r = seen[f];
        if (!r) continue;
        if (r.total > 0) frac += Math.min(1, r.loaded / r.total);
        if (r.total > 0 && r.loaded >= r.total) done += 1;
      }
      setProgress({ frac: frac / files.length, done, total: files.length });
    });
    s2.createSession = factory;
    pr.createSession = factory;
    setPanel((p) => ({ ...p, phase: "loading" }));
    setProgress({ frac: 0, done: 0, total: files.length });
    await s2.load();
    if (policy) await pr.load();
    setProgress(null);
  }, [getPolicy, getS2]);

  const begin = useCallback((gen: number, c: Cfg) => {
    const prev = chainRef.current;
    const stale = () => gen !== genRef.current;
    chainRef.current = (async () => {
      await prev;
      if (stale()) return;
      try {
        setProgress(null);
        setPaused(false);
        setNotice(null);
        setView(null);
        pausedRef.current = false;
        loopRef.current = null;
        groundTraceRef.current = null;
        // the scene first (fast, no model needed)
        const ms = await makeScene(c);
        if (stale()) return;
        madeRef.current = ms;
        setMade(ms);
        const w = new World(ms.scene);
        worldRef.current = w;
        setPanel({ ...emptyPanel(), phase: "waiting" });
        await sleep(0); // let React mount the canvas
        paint(w);
        setChips(exampleChips(ms.scene));

        const s2 = getS2();
        if (!s2.manifest) {
          const lm = await s2.loadManifest("/model/lang");
          setLangManifest(lm);
          if (stale()) return;
        }
        if (c.say === null) return;
        const words = wordsOf(c.say);
        wordsRef.current = words;
        const unknown = (s2.tok as NonNullable<typeof s2.tok>)
          .tokenize(words.join(" ")).unknown;
        if (unknown.length) { setNotice(LANG.unknownWords(unknown)); return; }
        const route = routeOf(words);
        if (route === "empty") return;
        if (route === "unrouted") { setNotice(LANG.unrouted); return; }

        await loadModels(gen, route === "instruction");
        if (stale()) return;

        if (route === "question") {
          setView({ mode: "question", words, thinking: true, trace: null,
                    grounded: null, current: null, checks: [], end: null,
                    answer: null, truth: null, meant: null });
          setPanel((p) => ({ ...p, phase: "thinking" }));
          const p = await s2.predict(w.renderObs(), words);
          if (stale()) return;
          setS2ms(p.ms);
          setView({ mode: "question", words, thinking: false,
                    trace: p.trace, grounded: null, current: null,
                    checks: [], end: null, answer: p.answer, truth: null,
                    meant: null });
          setPanel((q) => ({ ...q, phase: "answered", ms: p.ms }));
          return;
        }
        const loop = newLoop(words, null);
        showLoop(loop, true, 0);
        await runLoop(gen);
      } catch (e) {
        if (stale()) return;
        const msg = e instanceof Error ? e.message : String(e);
        setProgress(null);
        setPanel((p) => ({ ...p, phase: "error", error: msg }));
      }
    })();
  }, [getS2, loadModels, newLoop, paint, runLoop, showLoop]);

  // (re)start whenever the scene or the text changes
  useEffect(() => {
    if (!hydrated) return;
    genRef.current += 1;
    pendingNudgeRef.current = null;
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
    // a new scene keeps no text: its colours and positions differ
    const seed = String(Math.floor(Math.random() * 1e9));
    setSeedInput(seed);
    setText("");
    setCfg({ ...cfg, seed, say: null });
  };
  const say = (t: string) => {
    const s = t.trim();
    setText(s);
    const next = { ...cfg, say: s === "" ? null : s };
    if (sameCfg(next, cfg)) restart();
    else setCfg(next);
  };
  const nudge = () => {
    if (loopRef.current === null || !loopRef.current.state.grounded) return;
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

  const ended = panel.phase === "declared" || panel.phase === "timeout";
  const canNudge = view?.mode === "instruction" && view.grounded !== null
    && (panel.phase === "running" || ended);
  const isExample = sameCfg(cfg, DEFAULT_CFG);
  const label = view?.current
    ? LANG.working(pairText(view.current[0], view.current[1]))
    : TASK.name;

  return (
    <main className={styles.page}>
      <header>
        <h1 className={styles.h1}>{SITE.heading}</h1>
        <p className={styles.lede}>{SITE.intro}</p>
        <p className={styles.modelLink}>
          <Link href="/model">{SITE.modelLink}</Link>
        </p>
      </header>

      <form className={styles.ask}
        onSubmit={(e) => { e.preventDefault(); say(text); }}>
        <label htmlFor="say">{LANG.boxLabel}</label>
        <div className={styles.askRow}>
          <input id="say" className={styles.input} value={text}
            placeholder={LANG.boxPlaceholder} spellCheck={false}
            autoComplete="off" autoCapitalize="none"
            onChange={(e) => setText(e.target.value)} />
          <button type="submit" className={`${styles.btn} ${styles.btnPrimary}`}>
            {LANG.run}</button>
        </div>
        {notice && (
          <p className={styles.notice} role="alert">{notice}</p>)}
        {chips.length > 0 && (
          <div className={styles.field}>
            <span className={styles.small}>{LANG.chipsLabel}</span>
            <ul className={styles.chips}>
              {chips.map((c) => (
                <li key={c.text}>
                  <button type="button" className={styles.chip}
                    onClick={() => say(c.text)}>
                    <span className={styles.chipKind}>
                      {LANG.chipKinds[c.kind]}</span>{c.text}
                  </button>
                </li>))}
            </ul>
          </div>)}
        {isExample && (
          <p className={styles.exampleNote}>{EXAMPLE.note}</p>)}
      </form>

      <div className={styles.instr}>
        <div className={styles.field}>
          <label className={styles.check}>
            <input type="checkbox" checked={cfg.nearMiss}
              onChange={(e) => setCfg({ ...cfg,
                                        nearMiss: e.target.checked })} />
            {LANG.nearMiss}
          </label>
          <span className={styles.small}>
            {cfg.nearMiss && made?.nearMissUnavailable
              ? LANG.nearMissNone : LANG.nearMissHint}
          </span>
        </div>
      </div>

      <div className={styles.controls}>
        <button type="button" className={styles.btn} onClick={newScene}>
          {UI.newScene}</button>
        <button type="button" className={styles.btn} onClick={restart}>
          {UI.replay}</button>
        <button type="button" className={styles.btn} onClick={togglePause}
          disabled={panel.phase !== "running" && panel.phase !== "thinking"}>
          {paused ? UI.resume : UI.pause}</button>
        <button type="button" className={styles.btn} onClick={nudge}
          disabled={!canNudge} aria-describedby="nudge-hint">
          {UI.nudge}</button>
      </div>

      <p id="nudge-hint" className={styles.small}>
        {UI.nudgeHint(NUDGE_MIN, NUDGE_MAX)}</p>

      <div className={styles.stage}>
        <ScenePanel label={label} panel={panel} paused={paused}
          canvasRef={canvasRef} progress={progress} onRetry={restart} />
        {view ? <LangPanel v={view} /> : (
          <section className={styles.lang}>
            <h2 className={styles.h2}>{LANG.panelTitle}</h2>
            <p className={styles.small}>{LANG.waiting}</p>
          </section>)}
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

      <Details manifest={manifest} langManifest={langManifest} panel={panel}
        s2ms={s2ms} />
    </main>
  );
}
