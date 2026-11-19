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
 * Concurrency rule: onnxruntime-web wasm sessions must not run
 * concurrently, so ONE chain (chainRef) runs everything that touches a
 * runner: the scene build, then the driver; every runner call is awaited
 * before the next starts, so a question at a step boundary is safe. Only
 * the driver steps the world. A rebuild bumps genRef, and work of an
 * older generation stops touching state at its next check.
 */

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Settle } from "../../lib/drag";
import { World } from "../../lib/episode";
import {
  LangManifest, PEDESTAL, Pair, System2Runner, routeOf,
} from "../../lib/lang";
import {
  PolicyLow, RunnerSystem2, SystemLoop, tMaxForPairs, trackerForPairs,
} from "../../lib/loop";
import { Chip } from "../../lib/phrases";
import {
  Manifest, PolicyRunner, progressSessionFactory,
} from "../../lib/policy";
import { HI } from "../../lib/raster";
import { OBJ_COLOR_NAMES, Scene4Spec, TILE_COLOR_NAMES } from "../../lib/scenes4";
import {
  Entry, Pending, Queued, RunStatus, canSend, conversationSays, enqueueTyped,
  messageKind, replayQueue, runStatusOf, startingRun, stoppedRun,
} from "../chat";
import { EXAMPLE, SITE, TASK, UI, LANG, pairText } from "../content";
import {
  Cfg, cfgFromQuery, chipsNow, makeScene, meantNow, queryFromCfg, wordsOf,
} from "../tasks";
import Chat from "./Chat";
import Legend from "./Legend";
import Readout from "./Readout";
import ScenePanel, { PanelState, Phase, emptyPanel } from "./ScenePanel";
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
  meant: Pair[] | null;
  /** the language-model call it is waiting for */
  pending: Pending | null;
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** x of a destination word in a scene. */
function destX(s: Scene4Spec, dw: string): number {
  if (dw === PEDESTAL) return s.pedX;
  const ti = (TILE_COLOR_NAMES as readonly string[]).indexOf(dw);
  return ti === s.tileColors[0] ? s.tileXa : s.tileXb;
}

function slotOf(s: Scene4Spec, oc: string): number {
  const ci = (OBJ_COLOR_NAMES as readonly string[]).indexOf(oc);
  return s.objects.findIndex((o) => o.colorIdx === ci);
}

const withRun = (e: Entry, r: RunStatus): Entry =>
  e.kind === "instruction" || e.kind === "moved" ? { ...e, run: r } : e;

const stopRun = (e: Entry, why: "replaced" | "moved"): Entry =>
  (e.kind === "instruction" || e.kind === "moved") && e.run
    ? withRun(e, stoppedRun(e.run, why)) : e;

export default function Viewer() {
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
    if (i < 0) return null;
    return Math.abs(w.engine.bodies[i].x - destX(s, p[1]));
  }, []);

  // ---- models ----------------------------------------------------------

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
    });
    s2.createSession = factory;
    pr.createSession = factory;
    if (stale()) return;
    setPanel((p) => ({ ...p, phase: "loading" }));
    setProgress({ frac: 0, done: 0, total: files.length });
    await s2.load();
    if (policy) await pr.load();
    setProgress(null);
  }, [getPolicy, getS2]);

  // ---- runs --------------------------------------------------------------

  /** Show a run's state in its entry and the scene panel. */
  const showRun = useCallback((gen: number, run: Run, thinking: boolean,
                               ms: number) => {
    if (gen !== genRef.current || run !== runRef.current) return;
    const st = run.loop.state;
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
  const newRun = useCallback((gen: number, words: string[] | null,
                              grounded: Pair[] | null, meant: Pair[] | null,
                              prev: Uint8Array | null,
                              entryId: number): Run => {
    const scene = sceneRef.current as Scene4Spec;
    const runner = s2Ref.current as System2Runner;
    const lm = runner.manifest as LangManifest;
    const s2 = new RunnerSystem2(runner);
    const run: Run = { loop: null as unknown as SystemLoop, entryId, meant,
                       pending: null };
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
      tMaxFor: (g) => tMaxForPairs(meant ?? g),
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
    const run = newRun(gen, words, null, meant, prevObsRef.current, id);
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
    const next = newRun(gen, null, grounded, run.meant, null, movedId);
    runRef.current = next;
    showRun(gen, next, true, 0);
  }, [newRun, patch, refreshChips, showRun]);

  /** The driver: holds while an object is held, settles a drop, sends
   * queued messages between steps of the current run, paced to STEP_MS;
   * returns when nothing is left. */
  const drive = useCallback(async (gen: number) => {
    const stale = () => gen !== genRef.current;
    try {
      for (;;) {
        if (stale()) return;
        if (heldRef.current) { await sleep(50); continue; }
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
  }, [paint, refreshChips, send, setQueue, settled, showRun]);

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
              ? { ...e, run: { ...e.run, cut: true } } : e);
    }
    if (moved && w) {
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
    resetDrag();
    setEntries(() => []);
    setQueue(replayQueue(c.says));
    setCfg(c);
    setSeedInput(c.seed);
    setPaused(false);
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

  const live = [...entries].reverse().find(
    (e) => e.kind === "instruction" || (e.kind === "moved" && e.run));
  const current = live && (live.kind === "instruction" || live.kind === "moved")
    && live.run && live.run.end === null ? live.run.current : null;
  const label = current ? LANG.working(pairText(current[0], current[1]))
    : TASK.name;

  return (
    <main className={styles.page}>
      <header>
        <h1 className={styles.h1}>{SITE.heading}</h1>
        <p className={styles.modelLink}>
          <Link href="/model">{SITE.modelLink}</Link>
        </p>
      </header>

      <div className={styles.controls}>
        <button type="button" className={styles.btn} onClick={newScene}>
          {UI.newScene}</button>
        <button type="button" className={styles.btn} onClick={resetScene}>
          {UI.resetScene}</button>
        <button type="button" className={styles.btn} onClick={togglePause}
          disabled={panel.phase !== "running" && panel.phase !== "thinking"
                    && !paused}>
          {paused ? UI.resume : UI.pause}</button>
      </div>

      <div className={styles.stage}>
        <ScenePanel label={label} panel={panel} paused={paused}
          canvasRef={canvasRef} canvasProps={canvasProps} announce={announce}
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
        </div>
      </details>

      <Readout manifest={manifest} langManifest={langManifest} panel={panel}
        s2ms={s2ms} />
    </main>
  );
}
