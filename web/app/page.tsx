"use client";

/**
 * toy-wm web viewer, world v2 / R3 (design research/2026-08-21_r3_design.md
 * §8). Scenes, rendering AND physics are bit-exact contracts with the
 * Python lab (owned engine, PCG32 seeds). v1 models removed (user
 * directive). The united multi-task policies run all three families;
 * the token override reproduces the R3 delegation finding live.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { Episode } from "../lib/episode";
import { Manifest, PolicyRunner, TASK_NULL } from "../lib/policy";
import { BANDS, generateScene } from "../lib/scenes";
import { AnyScene, BANDS2, generateScene2 } from "../lib/scenes2";
import { BANDS3, generateScene3 } from "../lib/scenes3";
import { GOALS4, Goal4, bindInstruction, generateScene4 } from "../lib/scenes4";
import { HI } from "../lib/raster";

type Task = "push" | "push_push" | "pick_place" | "commanded_marker";

const CELLS4 = ["o0_tile_a", "o0_tile_b", "o0_ped",
                "o1_tile_a", "o1_tile_b", "o1_ped"];

const ARM_BLURB: Record<string, string> = {
  dp: "united Diffusion Policy (one model, all 3 tasks) — DDIM-10 by default; untick fast for lab-faithful DDPM-100 (slow on phones)",
  l1: "united deterministic L1 head — matches dp at multi-task (R3), 3× cheaper to train",
  marker_ssm: "R4-form trunk (64% — position-only keypoints): watch it deliver the WRONG object with the marker in plain sight",
  marker_aux: "binding-SUPERVISED trunk (87%, R4.5): same data, +0.01M params of train-time scene-report — the wrong-object class is gone",
};
const TASK_META: Record<Task, {
  label: string; bands: Record<string, [number, number]> | string[];
  goal: string;
}> = {
  push: { label: "F1 push", bands: BANDS,
          goal: "push the object into its hollow marker" },
  push_push: { label: "F2 push-push", bands: BANDS2,
               goal: "push BOTH objects into their markers (either order)" },
  pick_place: { label: "F3 pick-place", bands: BANDS3,
                goal: "grip, carry and place the object ON the pedestal" },
  commanded_marker: { label: "F4 binding (R4.5)", bands: CELLS4,
                      goal: "deliver the COMMANDED object (see its marker) "
                        + "to its goal — tiles are pushed onto, the "
                        + "pedestal is placed onto" },
};
const TOKEN_LABELS = ["push", "push-push", "pick", "NULL"];

export default function Home() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const policyRef = useRef<PolicyRunner | null>(null);
  const episodeRef = useRef<Episode | null>(null);
  const runningRef = useRef(false);

  const [seedInput, setSeedInput] = useState("1234");
  const [band, setBand] = useState("B");   // doubles as the F4 instruction cell
  const [task, setTask] = useState<Task>("push");
  const [arm, setArm] = useState("dp");
  const [tokenOverride, setTokenOverride] = useState<number>(-1); // -1 = auto
  const [dpFast, setDpFast] = useState(true);
  const [scene, setScene] = useState<AnyScene | null>(null);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("loading models…");
  const [manifest, setManifest] = useState<Manifest | null>(null);

  const taskIdOf = useCallback((tk: Task, m: Manifest | null): number =>
    m?.task_ids?.[tk]
    ?? ({ push: 0, push_push: 1, pick_place: 2,
          commanded_marker: 0 } as Record<Task, number>)[tk], []);

  const applyToken = useCallback((tk: Task, override: number) => {
    const runner = policyRef.current;
    if (!runner) return;
    runner.taskId = override >= 0 ? override : taskIdOf(tk, manifest);
  }, [manifest, taskIdOf]);

  const paint = useCallback((ep: Episode) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const rgb = ep.render256();
    const img = new ImageData(HI, HI);
    for (let i = 0; i < HI * HI; i++) {
      img.data[i * 4] = rgb[i * 3];
      img.data[i * 4 + 1] = rgb[i * 3 + 1];
      img.data[i * 4 + 2] = rgb[i * 3 + 2];
      img.data[i * 4 + 3] = 255;
    }
    createImageBitmap(img).then((bmp) => {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    });
  }, []);

  const stop = useCallback(() => {
    runningRef.current = false;
    setRunning(false);
  }, []);

  const loadScene = useCallback(async (seedPath: string, b: string,
                                       tk?: Task) => {
    stop();
    const t = tk ?? task;
    let s: AnyScene;
    if (t === "commanded_marker") {
      const base = await generateScene4(seedPath.replace(/\/[A-Za-z_0-9]+\/0$/, ""));
      const objSlot = Number(b[1]);
      const goalSlot = b.slice(3) as Goal4;
      s = bindInstruction(base, objSlot, goalSlot, true);
    } else {
      const gen = t === "push_push" ? generateScene2
        : t === "pick_place" ? generateScene3 : generateScene;
      s = await gen(seedPath, b);
    }
    setScene(s);
    const ep = new Episode(s);
    episodeRef.current = ep;
    policyRef.current?.reset();
    applyToken(t, tokenOverride);
    paint(ep);
    setStatus(`scene ${seedPath} — press Run`);
  }, [applyToken, paint, stop, task, tokenOverride]);

  useEffect(() => {
    const runner = new PolicyRunner();
    policyRef.current = runner;
    runner.loadManifest("/model").then((m) => {
      setManifest(m);
      const firstArm = m.tasks?.push?.[0] ?? Object.keys(m.models)[0];
      setArm(firstArm);
      runner.setArm(firstArm);
      setStatus("models loaded — create a scene");
      loadScene(`web/${seedInput}/${band}/0`, band);
    }).catch((e) => setStatus(`model load failed: ${e}`));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const run = useCallback(async () => {
    const ep = episodeRef.current;
    const runner = policyRef.current;
    if (!ep || !runner || runningRef.current) return;
    runningRef.current = true;
    setRunning(true);
    while (runningRef.current) {
      const t0 = performance.now();
      let st;
      try {
        st = await ep.tick(runner);
      } catch (e) {
        setStatus(`runtime error: ${e}`);
        break;
      }
      paint(ep);
      const ms = performance.now() - t0;
      const tok = runner.taskId;
      const tokNote = tokenOverride >= 0 ? `  tok=${TOKEN_LABELS[tok]}!` : "";
      setStatus(
        `[${runner.currentArm()}]${tokNote} t=${st.t}` +
        `  |target−goal|=${st.dist.toFixed(1)}u  ${ms.toFixed(0)}ms/step` +
        (st.done ? (st.success ? "  ✅ SUCCESS" : "  ⏱ timeout") : ""));
      if (st.done) break;
      const wait = Math.max(0, 100 - ms);
      await new Promise((r) => setTimeout(r, wait));
    }
    runningRef.current = false;
    setRunning(false);
  }, [paint, tokenOverride]);

  const switchArm = useCallback((a: string) => {
    setArm(a);
    policyRef.current?.setArm(a);
    if (scene) loadScene(scene.seedPath, band);
  }, [band, loadScene, scene]);

  const switchTask = useCallback((tk: Task) => {
    setTask(tk);
    const b0 = tk === "commanded_marker" ? "o0_tile_a" : "B";
    setBand(b0);
    setTokenOverride(-1);
    loadScene(`web/${seedInput}/${b0}/0`, b0, tk);
  }, [loadScene, seedInput]);

  const switchToken = useCallback((v: number) => {
    setTokenOverride(v);
    const runner = policyRef.current;
    if (runner) runner.taskId = v >= 0 ? v : taskIdOf(task, manifest);
    if (scene) loadScene(scene.seedPath, band);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [band, manifest, scene, task, taskIdOf]);

  const newRandom = useCallback(() => {
    const s = String(Math.floor(Math.random() * 1e9));
    setSeedInput(s);
    loadScene(`web/${s}/${band}/0`, band);
  }, [band, loadScene]);

  const info = manifest?.models[arm];
  const armList = manifest?.tasks?.[task] ?? Object.keys(manifest?.models ?? {});

  return (
    <main style={{ fontFamily: "monospace", maxWidth: 620, margin: "2rem auto",
                   padding: "0 1rem" }}>
      <h1 style={{ fontSize: "1.3rem" }}>toy-wm — policy viewer (R3–R4.5)</h1>
      <p style={{ fontSize: "0.8rem", opacity: 0.75 }}>
        Scenes, rendering <b>and physics</b> are bit-exact with the Python
        lab (owned engine v2, PCG32 seed contract). Policy rollouts can
        diverge from the lab at NN-inference float level (~1e-6/call) at
        contact bifurcations — physics replay of identical actions cannot.
      </p>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap",
                    alignItems: "center", margin: "0.8rem 0" }}>
        <label>task <select value={task}
          onChange={(e) => switchTask(e.target.value as Task)}>
          {(Object.keys(TASK_META) as Task[]).map((t) =>
            <option key={t} value={t}>{TASK_META[t].label}</option>)}
        </select></label>
        <label>arm <select value={arm}
          onChange={(e) => switchArm(e.target.value)}>
          {armList.map((a) => <option key={a}>{a}</option>)}
        </select></label>
        <label>seed <input value={seedInput}
          onChange={(e) => setSeedInput(e.target.value)}
          style={{ width: 100 }} /></label>
        <label>band <select value={band}
          onChange={(e) => setBand(e.target.value)}>
          {(Array.isArray(TASK_META[task].bands)
            ? TASK_META[task].bands as string[]
            : Object.keys(TASK_META[task].bands)).map((b) =>
            <option key={b}>{b}</option>)}
        </select></label>
        <button onClick={() => loadScene(`web/${seedInput}/${band}/0`, band)}>
          Load seed</button>
        <button onClick={newRandom}>New random</button>
        <button onClick={running ? stop : run}
          disabled={!scene}>{running ? "Pause" : "Run"}</button>
        <button onClick={() => scene && loadScene(scene.seedPath, band)}
          disabled={!scene}>Reset</button>
        {arm.includes("dp") && (
          <label style={{ fontSize: "0.8rem" }}>
            <input type="checkbox" checked={dpFast}
              onChange={(e) => {
                setDpFast(e.target.checked);
                if (policyRef.current)
                  policyRef.current.ddimSteps = e.target.checked ? 10 : 0;
              }} /> fast (DDIM-10)
          </label>
        )}
        <label style={{ fontSize: "0.8rem" }}>token <select
          value={tokenOverride}
          onChange={(e) => switchToken(Number(e.target.value))}>
          <option value={-1}>auto</option>
          {[0, 1, 2, TASK_NULL].map((v) =>
            <option key={v} value={v}>{TOKEN_LABELS[v]}</option>)}
        </select></label>
      </div>
      <p style={{ fontSize: "0.75rem", opacity: 0.8, margin: "0.3rem 0" }}>
        {ARM_BLURB[arm] ?? ""} {info ? `· held-out ${info.heldout}` : ""}
      </p>
      {tokenOverride >= 0 && (
        <p style={{ fontSize: "0.75rem", color: "#c60", margin: "0.3rem 0" }}>
          token override: the R3 delegation finding, live — a wrong token
          makes the policy run the token&apos;s SKILL on this scene (watch it
          push into the pedestal, or lift and hover on a push scene).
          NULL feeds an embedding row the model never trained on.
        </p>
      )}
      <canvas ref={canvasRef} width={512} height={512}
        style={{ width: "100%", imageRendering: "pixelated",
                 border: "1px solid #444" }} />
      <p style={{ fontSize: "0.85rem" }}>{status}</p>
      {manifest && (
        <p style={{ fontSize: "0.7rem", opacity: 0.6 }}>
          {arm}: {info?.ckpt} @ {manifest.code_git_sha?.slice(0, 8)} —{" "}
          {TASK_META[task].goal}. Same seed + same arm replays the same
          scene; switch arms or tokens to compare on an identical scene.
        </p>
      )}
    </main>
  );
}
