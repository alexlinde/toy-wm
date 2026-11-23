"use client";

/**
 * toy-wm viewer: a conversation with the language layer about one scene.
 * System 2 (lib/lang.ts) grounds an instruction once and drives the
 * policy through the loop (lib/loop.ts, twin of toy_wm/lang/loop.py); a
 * question is answered from the current frame. Scenes, rendering AND
 * physics are bit-exact contracts with the Python lab (owned engine,
 * PCG32 seeds); see content.ts for all copy and tasks.ts for the URL.
 *
 * Turn lifecycle. The scene is built only by rebuild() (first load, New
 * scene, a loaded seed, Reset scene, retry); every message acts on the
 * world as it is. Messages go into a queue that ONE driver (drive) works
 * through, interleaved with the steps of the current instruction's run:
 *  - an instruction stops the current run (at a step boundary) and
 *    starts a fresh loop on the same world: its own grounding, step
 *    budget, trackers, policy reset;
 *  - a question is answered from the frame at the next step boundary,
 *    then the run carries on;
 *  - a link's messages are replayed in order, each waiting for the
 *    previous instruction's run to end; typing takes over from a replay.
 * Dragging an object (useSceneDrag) holds everything at the next step
 * boundary while it is held. After a drop that changed the world the
 * driver settles it (still steps under the real physics until at rest)
 * and, if an instruction was running when the object was picked up,
 * restarts that instruction from what-now (same grounding, fresh loop
 * and budget). A drop after a run has ended restarts nothing.
 *
 * Demonstrate mode (Take over; lib/demo.ts) is a state of the same
 * driver. The button only asks (demoRef, pending); at its next step
 * boundary the driver lets a run that is starting make its grounding
 * call, then stops the current run ("you took over") and starts
 * recording the pair it was working on. From then on each driver tick
 * reads the person's input (useDemoInput) and takes one control step
 * through World.step only if there is input or something still moves;
 * every step taken is recorded. Messages wait in the queue. Finish and
 * Discard are also requests the driver picks up: Finish closes the
 * recording, settles the world, checks the lab rule for the pair and
 * saves it (DemoStore); Discard drops it. Either way the conversation
 * then carries on from the world as it is. A rebuild drops it too.
 *
 * The World model switch (R9 #31; lib/wm.ts) is off by default and
 * nothing of the world model loads until it is first turned on; the
 * driver then loads it at its next step boundary (with the same progress
 * display as the other models). While it is on, a plan hook on the
 * policy forecasts each re-plan from what the policy sees: the policy
 * draws the manifest's chooser.k candidate plans, the hook picks the one
 * whose forecast brings the instructed object nearest its destination,
 * and the scene draws each object's forecast under the chosen plan and
 * the instructed object's under the others. A live line names the choice.
 * Drawings last until the next re-plan. The switch takes effect at the
 * next re-plan. Off, the policy runs with no hook, exactly as before. If
 * the world model fails to load, the switch turns off with a notice and
 * the page carries on (a failure of the policy or language model stops
 * it, as before).
 *
 * Concurrency rule: onnxruntime-web wasm sessions must not run
 * concurrently, so ONE chain (chainRef) runs everything that touches a
 * runner: the scene build, then the driver; every runner call is awaited
 * before the next starts, so a question at a step boundary is safe. Only
 * the driver steps the world. A rebuild bumps genRef, and work of an
 * older generation stops touching state at its next check.
 */

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DEMO_CAP, DemoFinish, DemoInput, DemoMeta, DemoPage, DemoRecorder,
  DemoState, DemoStore, StepGate, buildDemo, demoFile, demoFileName, demoId,
  demoInputStep, noKeys, sceneLabDict, serializeDemoFile,
} from "../../lib/demo";
import { Settle } from "../../lib/drag";
import { World } from "../../lib/episode";
import {
  LangManifest, PEDESTAL, Pair, System2Runner, routeOf,
} from "../../lib/lang";
import {
  PolicyLow, RunnerSystem2, SystemLoop, pageTMaxForPairs, trackerForPairs,
} from "../../lib/loop";
import { Chip } from "../../lib/phrases";
import {
  Manifest, PolicyRunner, progressSessionFactory,
} from "../../lib/policy";
import { ModelStore, browserModelStore } from "../../lib/modelCache";
import { HI } from "../../lib/raster";
import { OBJ_COLOR_NAMES, Scene4Spec, TILE_COLOR_NAMES } from "../../lib/scenes4";
import {
  ForecastHook, ForecastView, WMManifest, WorldModelRunner,
} from "../../lib/wm";
import {
  Entry, Pending, Queued, RunStatus, canSend, conversationSays, demoVerdict,
  enqueueTyped,
  messageKind, replayQueue, runStatusOf, startingRun, stoppedRun,
} from "../chat";
import { EXAMPLE, SITE, TASK, UI, LANG, pairText } from "../content";
import {
  Cfg, cfgFromQuery, chipsNow, makeScene, meantNow, queryFromCfg, wordsOf,
} from "../tasks";
import Chat from "./Chat";
import { drawForecast } from "./forecast";
import Legend from "./Legend";
import Readout from "./Readout";
import ScenePanel, { PanelState, Phase, emptyPanel } from "./ScenePanel";
import { useDemoInput } from "./useDemoInput";
import { Held, objectName, outlineHeld, useSceneDrag } from "./useSceneDrag";
import styles from "./viewer.module.css";

const STEP_MS = 100;

interface Progress { frac: number; done: number; total: number }

/** The current instruction's run: its loop, the entry that shows it
 * (the instruction, or the move that restarted it) and what its words
 * meant on the frame it started on. */
interface Run {
  loop: SystemLoop;
  entryId: number;
  /** the instruction's words (a restart keeps the original's) */
  words: string[];
  meant: Pair[] | null;
  /** the language-model call it is waiting for */
  pending: Pending | null;
}

/** A demonstration: asked for (active null) until the driver starts it;
 * Finish / Discard are requests the driver picks up. */
interface DemoSession {
  request: "finish" | "discard" | null;
  active: {
    meta: DemoMeta;
    entryId: number;
    rec: DemoRecorder;
    gate: StepGate;
    /** set by Finish: the recording's end and the settle + rule check */
    end: DemoState | null;
    fin: DemoFinish | null;
  } | null;
}

/** What the controls show of a demonstration. */
interface DemoUi {
  active: boolean;
  finishing: boolean;
  grip: boolean;
  steps: number;
  pair: Pair | null;
}

const freshInput = (): DemoInput => ({ target: null, keys: noKeys(),
                                       slow: false, grip: false });

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

function slotOf(s: Scene4Spec, oc: string): number {
  const ci = (OBJ_COLOR_NAMES as readonly string[]).indexOf(oc);
  return s.objects.findIndex((o) => o.colorIdx === ci);
}

/** x of a destination word in a world: the pedestal, a tile, or an
 * object (a stack's base, where it is now); null if absent. */
function destX(s: Scene4Spec, w: World, dw: string): number | null {
  if (dw === PEDESTAL) return s.pedX;
  const bi = slotOf(s, dw);
  if (bi >= 0) return w.engine.bodies[bi].x;
  const ti = (TILE_COLOR_NAMES as readonly string[]).indexOf(dw);
  return ti === s.tileColors[0] ? s.tileXa
    : ti === s.tileColors[1] ? s.tileXb : null;
}

const withRun = (e: Entry, r: RunStatus): Entry =>
  e.kind === "instruction" || e.kind === "moved" ? { ...e, run: r } : e;

const stopRun = (e: Entry, why: "replaced" | "moved" | "tookOver"): Entry =>
  (e.kind === "instruction" || e.kind === "moved") && e.run
    ? withRun(e, stoppedRun(e.run, why)) : e;

export default function Viewer() {
  const modelStoreRef = useRef<ModelStore | null>(null);
  const policyRef = useRef<PolicyRunner | null>(null);
  const s2Ref = useRef<System2Runner | null>(null);
  const worldRef = useRef<World | null>(null);
  const sceneRef = useRef<Scene4Spec | null>(null);
  const runRef = useRef<Run | null>(null);
  /** the observation one step before the world's current state (null: at
   * rest: a fresh scene, or after a drop has settled) */
  const prevObsRef = useRef<Uint8Array | null>(null);
  const queueRef = useRef<Queued[]>([]);
  const entriesRef = useRef<Entry[]>([]);
  const nextIdRef = useRef(0);
  const genRef = useRef(0);
  const chainRef = useRef<Promise<void>>(Promise.resolve());
  const pausedRef = useRef(false);
  const heldRef = useRef<Held | null>(null);
  /** a drop is settling */
  const settleRef = useRef<Settle | null>(null);
  /** the run that was in progress when an object was picked up; it
   * restarts once the drop has settled */
  const restartRef = useRef<Run | null>(null);
  /** a run in its still period (it said done) when an object was picked
   * up; a move ends it without its lab rule check */
  const stillRunRef = useRef<Run | null>(null);
  /** the latest "moved" entry (a restarted run is shown under it) */
  const movedIdRef = useRef<number | null>(null);
  /** the badge before a pick-up, for a drop that changed nothing */
  const phaseBeforeHoldRef = useRef<Phase>("waiting");
  /** the drag hook's after-step fix (set once the hook has run) */
  const fixHeldRef = useRef<() => void>(() => {});
  const canvasRef = useRef<HTMLCanvasElement>(null);
  /** the page seed of the current scene */
  const seedRef = useRef("");
  /** the latest run whose grounding is known (Take over's pair) */
  const lastGroundedRef = useRef<Run | null>(null);
  /** an object was dragged in this scene */
  const editedRef = useRef(false);
  const demoRef = useRef<DemoSession | null>(null);
  const inputRef = useRef<DemoInput>(freshInput());
  const storeRef = useRef<DemoStore | null>(null);
  const wmRef = useRef<WorldModelRunner | null>(null);
  const hookRef = useRef<ForecastHook | null>(null);
  /** "World model" (mirrors the switch's state for the driver) */
  const worldModelRef = useRef(false);
  /** the latest re-plan's forecast, drawn until the next one */
  const forecastRef = useRef<ForecastView | null>(null);

  /** Forget the latest forecast: no outlines, no live line. */
  const clearForecast = useCallback(() => {
    forecastRef.current = null;
    setWmLine(null);
  }, []);

  /** what the scene was built from (its `says` are the replayed link) */
  const [cfg, setCfg] = useState<Cfg | null>(null);
  const [seedInput, setSeedInput] = useState("");
  const [text, setText] = useState("");
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [langManifest, setLangManifest] = useState<LangManifest | null>(null);
  const [panel, setPanel] = useState<PanelState>(emptyPanel());
  const [paused, setPaused] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [chips, setChips] = useState<Chip[]>([]);
  const [s2ms, setS2ms] = useState(0);
  const [entries, setEntriesState] = useState<Entry[]>([]);
  const [queued, setQueued] = useState<string[]>([]);
  const [canTake, setCanTake] = useState(false);
  const [demoUi, setDemoUi] = useState<DemoUi | null>(null);
  const [demoCount, setDemoCount] = useState(0);
  /** the scene's polite announcement */
  const [sceneSay, setSceneSay] = useState("");
  const [worldModel, setWorldModel] = useState(false);
  /** the live line of the latest re-plan's choice (null: nothing to say) */
  const [wmLine, setWmLine] = useState<string | null>(null);
  /** the world model failed to load (cleared when the switch is turned on) */
  const [wmFailed, setWmFailed] = useState(false);
  const [wmManifest, setWmManifest] = useState<WMManifest | null>(null);
  /** the panel's phase as last rendered (restored after a forecast load) */
  const phaseRef = useRef<Phase>("loading");
  useEffect(() => { phaseRef.current = panel.phase; }, [panel.phase]);

  const getPolicy = useCallback(() => {
    if (!policyRef.current) policyRef.current = new PolicyRunner();
    return policyRef.current;
  }, []);
  const getS2 = useCallback(() => {
    if (!s2Ref.current) s2Ref.current = new System2Runner();
    return s2Ref.current;
  }, []);

  // ---- transcript and queue state (refs mirrored into React state) ------

  const setEntries = useCallback((f: (es: Entry[]) => Entry[]) => {
    entriesRef.current = f(entriesRef.current);
    setEntriesState(entriesRef.current);
  }, []);
  const addEntry = useCallback((gen: number, e: Entry) => {
    if (gen === genRef.current) setEntries((es) => [...es, e]);
  }, [setEntries]);
  const patch = useCallback((gen: number, id: number,
                             f: (e: Entry) => Entry) => {
    if (gen !== genRef.current) return;
    setEntries((es) => es.map((e) => e.id === id ? f(e) : e));
  }, [setEntries]);
  const setQueue = useCallback((q: Queued[]) => {
    queueRef.current = q;
    setQueued(q.map((m) => m.text));
  }, []);

  /** Draw the world (and a ring around a held object). */
  const paint = useCallback(() => {
    const w = worldRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!w || !canvas || !ctx) return;
    const rgb = w.renderHi();
    const img = ctx.createImageData(HI, HI);
    for (let k = 0; k < HI * HI; k++) {
      img.data[k * 4] = rgb[k * 3];
      img.data[k * 4 + 1] = rgb[k * 3 + 1];
      img.data[k * 4 + 2] = rgb[k * 3 + 2];
      img.data[k * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const fv = forecastRef.current;
    const sc = sceneRef.current;
    if (fv && sc && worldModelRef.current) drawForecast(ctx, w, sc, fv);
    const h = heldRef.current;
    if (h) outlineHeld(ctx, w, h.slot);
    // the drawn state, for scripted checks of the page (read-only)
    const e = w.engine;
    canvas.dataset.state = JSON.stringify({
      bodies: e.bodies.map((b) => [b.x, b.z, b.half, b.shape]),
      ped: e.pedX, eff: [e.effX, e.effZ], latched: e.latchedIdx });
  }, []);

  const refreshChips = useCallback(() => {
    const s = sceneRef.current, w = worldRef.current;
    if (s && w) setChips(chipsNow(s, w.engine));
  }, []);

  /** distance of the pair's object to its destination, u */
  const distOf = useCallback((p: Pair | null): number | null => {
    const s = sceneRef.current, w = worldRef.current;
    if (!p || !s || !w) return null;
    const i = slotOf(s, p[0]);
    const dx = destX(s, w, p[1]);
    if (i < 0 || dx === null) return null;
    return Math.abs(w.engine.bodies[i].x - dx);
  }, []);

  // ---- models ----------------------------------------------------------

  const getStore = useCallback((): ModelStore => {
    if (!modelStoreRef.current) modelStoreRef.current = browserModelStore();
    return modelStoreRef.current;
  }, []);

  /** Load the graphs a message needs (once each), with byte progress. */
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
    }, getStore());
    s2.createSession = factory;
    pr.createSession = factory;
    if (stale()) return;
    setPanel((p) => ({ ...p, phase: "loading" }));
    setProgress({ frac: 0, done: 0, total: files.length });
    await s2.load();
    if (policy) await pr.load();
    setProgress(null);
  }, [getPolicy, getS2, getStore]);

  /** Attach the forecast hook to the policy while it is wanted and
   * loaded; otherwise the policy has no hook (the plain draw). */
  const syncHook = useCallback(() => {
    const wm = wmRef.current;
    const m = wm?.loadedManifest ?? null;
    const pr = getPolicy();
    if (!wm || !m || !wm.isLoaded() || !worldModelRef.current) {
      pr.planHook = null;
      return;
    }
    if (!hookRef.current) {
      hookRef.current = new ForecastHook(wm, () => sceneRef.current,
        m.chooser.k, (v) => {
          forecastRef.current = v;
          setWmLine(v.distance === null || v.dest === null ? null
            : UI.worldModelLive(v.k, v.chosen, v.distance, v.dest,
                v.base === null ? null
                  : `${OBJ_COLOR_NAMES[v.base.colour]} ${v.base.shape}`));
        });
    }
    pr.planHook = hookRef.current;
  }, [getPolicy]);

  /** Load the world model's graphs (once), with byte progress; called by
   * the driver at a step boundary. A failure does not stop the page: the
   * switch turns off (no hook, no outlines) with a notice, and the next
   * switch-on retries. */
  const loadWm = useCallback(async (gen: number) => {
    const stale = () => gen !== genRef.current;
    if (!wmRef.current) wmRef.current = new WorldModelRunner();
    const wm = wmRef.current;
    const before = phaseRef.current;
    try {
      let m = wm.loadedManifest;
      if (m === null) {
        m = await wm.loadManifest("/model/wm");
        setWmManifest(m);
      }
      if (!wm.isLoaded()) {
        const files = [m.encode_file, m.roll_file];
        const seen: Record<string, { loaded: number; total: number }> = {};
        wm.createSession = progressSessionFactory((file, loaded, total) => {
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
        }, getStore());
        setPanel((p) => ({ ...p, phase: "loading" }));
        setProgress({ frac: 0, done: 0, total: files.length });
        await wm.load();
        setProgress(null);
        if (!stale()) setPanel((p) => ({ ...p, phase: before }));
      }
    } catch (e) {
      console.warn("world model did not load:", e);
      worldModelRef.current = false;
      setWorldModel(false);
      setWmFailed(true);
      clearForecast();
      if (!stale()) {
        setProgress(null);
        setPanel((p) => p.phase === "loading" ? { ...p, phase: before } : p);
      }
    }
    syncHook();
    paint();
  }, [getStore, paint, syncHook]);

  // ---- runs --------------------------------------------------------------

  /** Show a run's state in its entry and the scene panel. */
  const showRun = useCallback((gen: number, run: Run, thinking: boolean,
                               ms: number) => {
    if (gen !== genRef.current || run !== runRef.current) return;
    const st = run.loop.state;
    if (st.grounded && lastGroundedRef.current !== run) {
      lastGroundedRef.current = run;
      setCanTake(true);
    }
    const scene = sceneRef.current as Scene4Spec;
    const status = runStatusOf(st, scene, run.meant, run.pending);
    patch(gen, run.entryId, (e) => withRun(e, status));
    const phase: Phase = thinking ? "thinking"
      : st.phase !== "ended" ? "running"
      : st.termination === "done" ? "declared"
      : st.termination === "timeout" ? "timeout" : "refused";
    setPanel((p) => ({ ...p, phase, t: st.t, tMax: st.tMax ?? p.tMax,
                       dist: distOf(st.pair ?? st.grounded?.[0] ?? null),
                       ms }));
  }, [distOf, patch]);

  /** A run on the current world, shown in entry `entryId`. `meant` (what
   * the words meant when the instruction started) sets the budget and the
   * trackers; `prev` is the observation one step before now (null: at
   * rest). Each language-model call is shown with its input as soon as it
   * is asked, its output once answered. */
  const newRun = useCallback((gen: number, instrWords: string[],
                              words: string[] | null,
                              grounded: Pair[] | null, meant: Pair[] | null,
                              prev: Uint8Array | null,
                              entryId: number): Run => {
    const scene = sceneRef.current as Scene4Spec;
    const runner = s2Ref.current as System2Runner;
    const lm = runner.manifest as LangManifest;
    const s2 = new RunnerSystem2(runner);
    clearForecast();
    const run: Run = { loop: null as unknown as SystemLoop, entryId,
                       words: instrWords, meant, pending: null };
    run.loop = new SystemLoop(worldRef.current as World, {
      ask: async (kind, prompt, frame) => {
        run.pending = { kind, t: run.loop.state.t, frame, prompt };
        showRun(gen, run, true, 0);
        const a = await s2.ask(kind, prompt, frame);
        run.pending = null;
        setS2ms(s2.lastMs);
        return a;
      },
    }, new PolicyLow(getPolicy(), prev), words, grounded, {
      kDone: lm.k_done,
      cadence: lm.cadence,
      tMaxFor: (g) => pageTMaxForPairs(meant ?? g),
      makeTracker: (g) => {
        const p = meant ?? g;
        return p ? trackerForPairs(scene, p) : null;
      },
      prevObs: prev,
    });
    return run;
  }, [getPolicy, showRun]);

  /** A new instruction: the current run stops where it is, and a fresh
   * loop starts on the same world. */
  const startInstruction = useCallback(async (gen: number, text: string,
                                              words: string[]) => {
    const prevRun = runRef.current;
    if (prevRun && !prevRun.loop.ended) {
      patch(gen, prevRun.entryId, (e) => stopRun(e, "replaced"));
    }
    runRef.current = null;
    pausedRef.current = false;
    setPaused(false);
    const scene = sceneRef.current as Scene4Spec;
    const meant = meantNow(scene, (worldRef.current as World).engine, words);
    const id = nextIdRef.current++;
    addEntry(gen, { kind: "instruction", id, text, words, meant,
                    run: startingRun() });
    await loadModels(gen, true);
    if (gen !== genRef.current) return;
    const run = newRun(gen, words, words, null, meant, prevObsRef.current,
                       id);
    runRef.current = run;
    showRun(gen, run, true, 0);
  }, [addEntry, loadModels, newRun, patch, showRun]);

  /** A question, answered from the frame as it is now. */
  const answer = useCallback(async (gen: number, text: string,
                                    words: string[]) => {
    const id = nextIdRef.current++;
    const frame = (worldRef.current as World).renderObs();
    addEntry(gen, { kind: "question", id, text, words, call: {
      kind: "question", t: 0, frame, prompt: words, trace: null,
      answer: null } });
    await loadModels(gen, false);
    if (gen !== genRef.current) return;
    setPanel((p) => ({ ...p, phase: "thinking" }));
    const p = await getS2().predict(frame, words);
    if (gen !== genRef.current) return;
    setS2ms(p.ms);
    patch(gen, id, (e) => e.kind === "question"
      ? { ...e, call: { ...e.call, trace: p.trace, answer: p.answer } } : e);
    const run = runRef.current;
    if (run && !run.loop.ended) showRun(gen, run, false, 0);
    else setPanel((q) => ({ ...q, phase: "answered", ms: p.ms }));
  }, [addEntry, getS2, loadModels, patch, showRun]);

  /** One message from the queue. */
  const send = useCallback(async (gen: number, text: string) => {
    const words = wordsOf(text);
    const tok = getS2().tok as NonNullable<System2Runner["tok"]>;
    const k = messageKind(words, routeOf(words),
                          tok.tokenize(words.join(" ")).unknown);
    if (k.kind === "empty") return;
    if (k.kind === "notice") {
      addEntry(gen, { kind: "notice", id: nextIdRef.current++, text, words,
                      notice: k.notice });
    } else if (k.kind === "question") await answer(gen, text, words);
    else await startInstruction(gen, text, words);
  }, [addEntry, answer, getS2, startInstruction]);

  /** A drop has settled: refresh the chips, and restart the instruction
   * that was running when the object was picked up (from what-now, as a
   * new run shown under the latest "moved" line). */
  const settled = useCallback((gen: number) => {
    settleRef.current = null;
    prevObsRef.current = null;
    refreshChips();
    const run = restartRef.current;
    restartRef.current = null;
    const movedId = movedIdRef.current;
    const grounded = run?.loop.state.grounded ?? null;
    if (!run || run !== runRef.current || !grounded || movedId === null) {
      setPanel((p) => ({ ...p, phase: "waiting", dist: null }));
      return;
    }
    patch(gen, run.entryId, (e) => stopRun(e, "moved"));
    const next = newRun(gen, run.words, null, grounded, run.meant, null,
                        movedId);
    runRef.current = next;
    showRun(gen, next, true, 0);
  }, [newRun, patch, refreshChips, showRun]);

  // ---- demonstrations ---------------------------------------------------

  /** Start a demonstration that was asked for: stop the current run and
   * record the pair it was working on (an ended run: its last pair, else
   * its first grounded one). False: nothing to demonstrate. */
  const beginDemo = useCallback((gen: number, d: DemoSession): boolean => {
    const cur = runRef.current;
    const run = cur && cur.loop.state.grounded ? cur : lastGroundedRef.current;
    const grounded = run?.loop.state.grounded ?? null;
    if (!run || !grounded) return false;
    const st = run.loop.state;
    const pair = st.pair ?? grounded[0];
    if (cur && !cur.loop.ended) {
      // it had said done: the check is not made (it would measure the
      // person's demonstration, not the robot)
      patch(gen, cur.entryId, (e) => st.phase === "still" && cur === run
        && (e.kind === "instruction" || e.kind === "moved") && e.run
        ? { ...e, run: { ...e.run, cut: "tookOver" } }
        : stopRun(e, "tookOver"));
    }
    runRef.current = null;
    pausedRef.current = false;
    setPaused(false);
    clearForecast();
    const w = worldRef.current as World;
    const scene = sceneRef.current as Scene4Spec;
    const id = nextIdRef.current++;
    addEntry(gen, { kind: "demo", id, pair, end: null });
    const now = new Date();
    inputRef.current.grip = w.gripPrev;
    d.active = {
      meta: {
        id: demoId(now), recorded_at: now.toISOString(),
        seed: seedRef.current, seed_path: scene.seedPath,
        scene: sceneLabDict(scene), words: run.words, meant: run.meant,
        grounded, pair, policy_steps_before: st.t,
        edited: editedRef.current,
      },
      entryId: id, rec: new DemoRecorder(w), gate: new StepGate(w),
      end: null, fin: null,
    };
    setDemoUi({ active: true, finishing: false, grip: w.gripPrev, steps: 0,
                pair });
    setPanel((p) => ({ ...p, phase: "demo", t: 0, tMax: DEMO_CAP,
                       dist: distOf(pair), ms: 0 }));
    setSceneSay(LANG.tookOver(pairText(pair[0], pair[1])));
    return true;
  }, [addEntry, distOf, patch]);

  /** The demonstration is over (saved or discarded): back to the
   * conversation, on the world as it is. */
  const endDemo = useCallback((say: string) => {
    demoRef.current = null;
    inputRef.current = freshInput();
    setDemoUi(null);
    refreshChips();
    setPanel((p) => ({ ...p, phase: "waiting", dist: null }));
    setSceneSay(say);
  }, [refreshChips]);

  /** One driver tick of a demonstration (the driver paces it). */
  const demoTick = useCallback(async (gen: number, d: DemoSession) => {
    const w = worldRef.current as World;
    const a = d.active;
    if (!a) return;
    const t0 = performance.now();
    if (a.fin) {
      // Finish: still steps until at rest (drawn at the page's pace), then
      // the lab rule (no motion left to draw)
      const settling = a.fin.settling;
      a.fin.step(w);
      if (!a.fin.done) {
        if (settling) {
          paint();
          await sleep(Math.max(0, STEP_MS - (performance.now() - t0)));
        }
        return;
      }
      paint();
      prevObsRef.current = null;
      const fin = a.fin;
      const store = storeRef.current as DemoStore;
      const { count, persisted } = store.add(
        buildDemo(a.meta, a.rec, a.end as DemoState, fin));
      setDemoCount(count);
      patch(gen, a.entryId, (e) => e.kind === "demo" ? { ...e, end: {
        kind: "saved", steps: a.rec.steps, verified: fin.verified, count,
        persisted } } : e);
      endDemo(`${LANG.demoEnd(a.rec.steps)} – `
        + `${LANG.verdict[demoVerdict(fin.verified)]}. `
        + (persisted ? LANG.demoSaved(count) : LANG.demoSavedVisit(count)));
      return;
    }
    if (d.request === "discard") {
      patch(gen, a.entryId, (e) => e.kind === "demo"
        ? { ...e, end: { kind: "discarded" } } : e);
      endDemo(LANG.demoDiscarded);
      return;
    }
    if (d.request === "finish") {
      d.request = null;
      if (a.rec.steps > 0) {
        a.end = a.rec.close(w);
        a.fin = new DemoFinish(w, a.meta.pair);
        setDemoUi((u) => u && { ...u, finishing: true });
        setPanel((p) => ({ ...p, phase: "settling" }));
        return;
      }
    }
    if (demoInputStep(w, a.rec, a.gate, inputRef.current,
                      () => { prevObsRef.current = w.renderObs(); })) {
      paint();
      const steps = a.rec.steps;
      setDemoUi((u) => u && { ...u, steps });
      setPanel((p) => ({ ...p, t: steps, dist: distOf(a.meta.pair),
                         ms: performance.now() - t0 }));
      if (a.rec.full) {
        d.request = "finish";
        setDemoUi((u) => u && { ...u, finishing: true });
      }
    }
    await sleep(Math.max(0, STEP_MS - (performance.now() - t0)));
  }, [distOf, endDemo, paint, patch]);

  /** The driver: holds while an object is held, settles a drop, sends
   * queued messages between steps of the current run, paced to STEP_MS;
   * returns when nothing is left. */
  const drive = useCallback(async (gen: number) => {
    const stale = () => gen !== genRef.current;
    try {
      for (;;) {
        if (stale()) return;
        if (heldRef.current) { await sleep(50); continue; }
        if (worldModelRef.current && !wmRef.current?.isLoaded()) {
          await loadWm(gen);
          continue;
        }
        const w = worldRef.current as World;
        const settle = settleRef.current;
        if (settle) {
          // still steps: the gripper stays put, its grip unchanged
          const t0 = performance.now();
          w.step([0, 0, w.gripPrev ? 1 : 0]);
          fixHeldRef.current();
          paint();
          if (settle.stepped(w.engine)) settled(gen);
          await sleep(Math.max(0, STEP_MS - (performance.now() - t0)));
          continue;
        }
        const run = runRef.current;
        const running = run !== null && !run.loop.ended;
        // a new run makes its t = 0 calls (grounding) before anything
        // else is sent, so every instruction shows what it understood
        const starting = running && run.loop.state.phase === "start";
        const demo = demoRef.current;
        if (demo && !demo.active && !starting) {
          // asked for and not started: Discard (or nothing to demonstrate)
          // drops the request; the run carries on
          if (demo.request === "discard" || !beginDemo(gen, demo)) {
            demoRef.current = null;
            inputRef.current = freshInput();
            setDemoUi(null);
          }
          continue;
        }
        if (demo && demo.active) {
          await demoTick(gen, demo);
          continue;
        }
        if (!starting && canSend(queueRef.current, running)) {
          const [m, ...rest] = queueRef.current;
          setQueue(rest);
          await send(gen, m.text);
          continue;
        }
        if (!running) return;
        if (pausedRef.current) { await sleep(100); continue; }
        const loop = run.loop;
        if (loop.nextStepAsks) showRun(gen, run, true, 0);
        const t0 = performance.now();
        await loop.step();
        if (stale()) return;
        prevObsRef.current = loop.prevObs;
        fixHeldRef.current();
        paint();
        showRun(gen, run, false, performance.now() - t0);
        if (loop.ended) refreshChips();
        else await sleep(Math.max(0, STEP_MS - (performance.now() - t0)));
      }
    } catch (e) {
      if (stale()) return;
      const msg = e instanceof Error ? e.message : String(e);
      setProgress(null);
      setPanel((p) => ({ ...p, phase: "error", error: msg }));
    }
  }, [beginDemo, demoTick, endDemo, loadWm, paint, refreshChips, send,
      setQueue, settled, showRun]);

  /** Queue the driver on the chain (a no-op if the running one picks
   * the work up first). */
  const kick = useCallback(() => {
    const gen = genRef.current;
    const prev = chainRef.current;
    chainRef.current = (async () => {
      await prev;
      if (gen === genRef.current) await drive(gen);
    })();
  }, [drive]);

  // ---- dragging ------------------------------------------------------------

  const onPick = useCallback(() => {
    clearForecast();
    const run = runRef.current;
    if (run && run.loop.state.phase === "still") stillRunRef.current = run;
    else if (!restartRef.current && run && !run.loop.ended) {
      restartRef.current = run;
    }
    setPanel((p) => {
      if (p.phase !== "held" && p.phase !== "settling") {
        phaseBeforeHoldRef.current = p.phase;
      }
      return p.phase === "loading" || p.phase === "error" ? p
        : { ...p, phase: "held" };
    });
  }, []);

  const onDrop = useCallback((slot: number, moved: boolean) => {
    const gen = genRef.current;
    const w = worldRef.current;
    const still = stillRunRef.current;
    stillRunRef.current = null;
    if (moved && still && still === runRef.current) {
      // it had said done: the move ends the run here, its lab rule check
      // not made (it would measure the user's move, not the robot's)
      runRef.current = null;
      patch(gen, still.entryId,
            (e) => (e.kind === "instruction" || e.kind === "moved") && e.run
              ? { ...e, run: { ...e.run, cut: "moved" } } : e);
    }
    if (moved && w) {
      editedRef.current = true;
      const [oc, shape] = objectName(w, slot);
      const id = nextIdRef.current++;
      movedIdRef.current = id;
      addEntry(gen, { kind: "moved", id, obj: oc, shape, run: null });
      settleRef.current = new Settle();
      setPanel((p) => p.phase === "loading" || p.phase === "error" ? p
        : { ...p, phase: "settling" });
    } else if (!settleRef.current) {
      // nothing changed: a run that was held carries on unrestarted
      restartRef.current = null;
      setPanel((p) => p.phase === "held"
        ? { ...p, phase: phaseBeforeHoldRef.current } : p);
    }
    kick();
  }, [addEntry, kick, patch]);

  const { canvasProps, announce, fixAfterStep, reset: resetDrag } =
    useSceneDrag({ heldRef, worldRef, canvasRef, repaint: paint, onPick,
                   onDrop });
  useEffect(() => { fixHeldRef.current = fixAfterStep; }, [fixAfterStep]);
  useEffect(() => { setSceneSay(announce); }, [announce]);

  /** Space or the grip button: the grip the person wants flips (the next
   * step applies it). */
  const toggleGrip = useCallback(() => {
    const a = demoRef.current?.active;
    if (!a || a.fin || demoRef.current?.request) return;
    const g = !inputRef.current.grip;
    inputRef.current.grip = g;
    setDemoUi((u) => u && { ...u, grip: g });
    setSceneSay(g ? UI.gripClosed : UI.gripOpened);
  }, []);
  const demoProps = useDemoInput({ inputRef, canvasRef, onGrip: toggleGrip });

  // saved demonstrations (localStorage when it works, else this visit)
  useEffect(() => {
    const store = new DemoStore(() => window.localStorage);
    storeRef.current = store;
    setDemoCount(store.count);
  }, []);

  /** Build the scene from scratch and replay the config's messages. */
  const rebuild = useCallback((c: Cfg) => {
    genRef.current += 1;
    const gen = genRef.current;
    const stale = () => gen !== genRef.current;
    runRef.current = null;
    prevObsRef.current = null;
    pausedRef.current = false;
    settleRef.current = null;
    restartRef.current = null;
    stillRunRef.current = null;
    movedIdRef.current = null;
    lastGroundedRef.current = null;
    editedRef.current = false;
    clearForecast();
    // a demonstration in progress is dropped (nothing saved)
    demoRef.current = null;
    inputRef.current = freshInput();
    seedRef.current = c.seed;
    resetDrag();
    setEntries(() => []);
    setQueue(replayQueue(c.says));
    setCfg(c);
    setSeedInput(c.seed);
    setPaused(false);
    setCanTake(false);
    setDemoUi(null);
    setProgress(null);
    setChips([]);
    const prev = chainRef.current;
    chainRef.current = (async () => {
      await prev;
      if (stale()) return;
      try {
        const scene = await makeScene(c.seed);
        if (stale()) return;
        sceneRef.current = scene;
        worldRef.current = new World(scene);
        setPanel({ ...emptyPanel(), phase: "waiting" });
        await sleep(0); // let React mount the canvas
        paint();
        refreshChips();
        const s2 = getS2();
        if (!s2.manifest) {
          const lm = await s2.loadManifest("/model/lang");
          setLangManifest(lm);
          if (stale()) return;
        }
      } catch (e) {
        if (stale()) return;
        const msg = e instanceof Error ? e.message : String(e);
        setPanel((p) => ({ ...p, phase: "error", error: msg }));
        return;
      }
      await drive(gen);
    })();
  }, [drive, getS2, paint, refreshChips, resetDrag, setEntries, setQueue]);

  // first load: the query string
  useEffect(() => {
    rebuild(cfgFromQuery(new URLSearchParams(window.location.search)));
    // stop all work on unmount
    return () => { genRef.current += 1; };
  }, [rebuild]);

  // shareable URL: the seed and the conversation's messages
  const says = useMemo(() => conversationSays(entries, queued),
                       [entries, queued]);
  const query = useMemo(() => cfg === null ? null
    : queryFromCfg({ seed: cfg.seed, says }), [cfg, says]);
  useEffect(() => {
    if (query === null) return;
    try {
      window.history.replaceState(null, "", `?${query}`);
    } catch { /* ignore */ }
  }, [query]);

  // ---- controls ------------------------------------------------------------

  const seed = cfg?.seed ?? EXAMPLE.seed;

  const sendText = (t: string) => {
    const s = t.trim();
    if (wordsOf(s).length === 0) return;
    setText("");
    setQueue(enqueueTyped(queueRef.current, s));
    kick();
  };
  const fresh = (s: string) => rebuild({ seed: s, says: [] });
  const loadSeed = (s: string) => { if (s.trim()) fresh(s.trim()); };
  const newScene = () => fresh(String(Math.floor(Math.random() * 1e9)));
  const resetScene = () => fresh(seed);
  const togglePause = () => {
    pausedRef.current = !pausedRef.current;
    setPaused(pausedRef.current);
  };

  /** The switch: on loads the world model at the driver's next step
   * boundary (until it has loaded; this is also the retry after a failed
   * load) and attaches the hook; off detaches the hook and clears the
   * outlines and the live line. */
  const setSwitch = (on: boolean) => {
    worldModelRef.current = on;
    setWorldModel(on);
    if (on) setWmFailed(false);
    else clearForecast();
    syncHook();
    paint();
    if (on && !wmRef.current?.isLoaded()) kick();
  };

  // demonstrations: the buttons only ask; the driver acts at its next tick
  const takeOver = () => {
    if (demoRef.current || !lastGroundedRef.current) return;
    demoRef.current = { request: null, active: null };
    inputRef.current = freshInput();
    pausedRef.current = false;
    setPaused(false);
    setDemoUi({ active: false, finishing: false, grip: false, steps: 0,
                pair: null });
    kick();
  };
  const finishDemo = () => {
    const d = demoRef.current;
    if (!d?.active || d.active.fin || d.request !== null
        || d.active.rec.steps === 0) return;
    d.request = "finish";
    setDemoUi((u) => u && { ...u, finishing: true });
  };
  const discardDemo = () => {
    const d = demoRef.current;
    if (!d || d.active?.fin || d.request !== null) return;
    d.request = "discard";
    setDemoUi((u) => u && { ...u, finishing: true });
  };
  /** The models the page runs, for the export file. */
  const pageInfo = async (): Promise<DemoPage> => {
    const get = async <T,>(url: string): Promise<T> => {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`fetch ${url}: HTTP ${r.status}`);
      return await r.json() as T;
    };
    const m = manifest ?? await get<Manifest>("/model/manifest.json");
    const lm = langManifest
      ?? await get<LangManifest>("/model/lang/manifest.json");
    return { policy: m.arm, policy_sha256: m.ckpt.sha256, lang: lm.id };
  };
  const downloadDemos = async () => {
    const demos = storeRef.current?.list() ?? [];
    if (demos.length === 0) return;
    const now = new Date();
    const text = serializeDemoFile(demoFile(demos, await pageInfo(), now));
    const url = URL.createObjectURL(new Blob([text],
                                             { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = demoFileName(now);
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  };
  const clearDemos = () => {
    const store = storeRef.current;
    if (!store || demoCount === 0) return;
    let yes = false;
    try {
      yes = window.confirm(UI.clearDemosConfirm(demoCount));
    } catch { /* no dialogs: do nothing */ }
    if (!yes) return;
    store.clear();
    setDemoCount(store.count);
  };

  const live = [...entries].reverse().find(
    (e) => e.kind === "instruction" || (e.kind === "moved" && e.run));
  const current = live && (live.kind === "instruction" || live.kind === "moved")
    && live.run && live.run.end === null ? live.run.current : null;
  const demoPair = demoUi?.pair ?? null;
  const label = demoPair ? UI.demoLabel(pairText(demoPair[0], demoPair[1]))
    : current ? LANG.working(pairText(current[0], current[1]))
    : TASK.name;
  const takeable = canTake && demoUi === null && panel.phase !== "held"
    && panel.phase !== "settling" && panel.phase !== "loading"
    && panel.phase !== "error";

  return (
    <main className={styles.page}>
      <header>
        <h1 className={styles.h1}>{SITE.heading}</h1>
        <p className={styles.modelLink}>
          <Link href="/model">{SITE.modelLink}</Link>
        </p>
      </header>

      <div>
        <div className={styles.controls}>
          <button type="button" className={styles.btn} onClick={newScene}>
            {UI.newScene}</button>
          <button type="button" className={styles.btn} onClick={resetScene}>
            {UI.resetScene}</button>
          {demoUi === null ? (
            <>
              <button type="button" className={styles.btn} onClick={togglePause}
                disabled={panel.phase !== "running"
                          && panel.phase !== "thinking" && !paused}>
                {paused ? UI.resume : UI.pause}</button>
              <button type="button" className={styles.btn} onClick={takeOver}
                disabled={!takeable}>{UI.takeOver}</button>
            </>
          ) : (
            <div className={styles.controlGroup} role="group"
              aria-label={UI.demoGroup}>
              <button type="button" className={styles.btn} onClick={toggleGrip}
                aria-pressed={demoUi.grip}
                disabled={!demoUi.active || demoUi.finishing}>
                {demoUi.grip ? UI.gripOpen : UI.gripClose}</button>
              <button type="button" className={`${styles.btn} ${styles.btnPrimary}`}
                onClick={finishDemo}
                disabled={!demoUi.active || demoUi.finishing
                          || demoUi.steps === 0}>
                {UI.finish}</button>
              <button type="button" className={styles.btn} onClick={discardDemo}
                disabled={demoUi.finishing}>{UI.discard}</button>
            </div>
          )}
          <label className={styles.switch}>
            <input type="checkbox" role="switch" checked={worldModel}
              onChange={(e) => setSwitch(e.target.checked)} />
            {UI.worldModel}
          </label>
        </div>
        <div role="status">
          {wmFailed && <p className={styles.notice}>{UI.forecastUnavailable}</p>}
        </div>
      </div>

      <div className={styles.stage}>
        <ScenePanel label={label}
          help={demoUi ? UI.sceneHelpDemo : UI.sceneHelp} panel={panel}
          paused={paused} wmLine={worldModel ? wmLine : null} canvasRef={canvasRef}
          canvasProps={demoUi ? demoProps : canvasProps} announce={sceneSay}
          progress={progress} onRetry={() => rebuild({ seed, says })} />
        <Chat entries={entries} queued={queued} chips={chips} text={text}
          onText={setText} onSend={sendText} />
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
          <div className={styles.controls}>
            <button type="button" className={styles.btn}
              onClick={() => { void downloadDemos(); }}
              disabled={demoCount === 0}>
              {UI.downloadDemos(demoCount)}</button>
            <button type="button" className={styles.btn} onClick={clearDemos}
              disabled={demoCount === 0}>{UI.clearDemos}</button>
          </div>
        </div>
      </details>

      <Readout manifest={manifest} langManifest={langManifest}
        wmManifest={wmManifest} panel={panel} s2ms={s2ms} />
    </main>
  );
}
