"use client";

/**
 * toy-wm web viewer (design note research/2026-08-20_web_viewer_design.md).
 * Scenes and rendering are byte-exact contracts with the Python side;
 * browser physics is approximate by declaration — the record of truth
 * stays Python/pymunk. All R1 arms are selectable for comparison
 * (user directive 2026-08-21).
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { Episode } from "../lib/episode";
import { Manifest, PolicyRunner } from "../lib/policy";
import { BANDS, generateScene } from "../lib/scenes";
import { AnyScene, BANDS2, generateScene2 } from "../lib/scenes2";
import { HI } from "../lib/raster";

const ARM_BLURB: Record<string, string> = {
  l1: "deterministic chunked L1 — the plain regression head (R1 bar PASS)",
  dp: "Diffusion Policy head — DDIM-10 by default; untick fast for the lab-faithful DDPM-100 (slow on phones)",
  act: "ACT-style CVAE head — the arm that missed the R1 bar (undershoots)",
  r2_dp: "R2 winner: diffusion head on the two-stage task — watch it re-engage stage 2",
  r2_l1: "R2 flat head — completes stage 1 then usually PARKS at the boundary (the G2-(ii) signature, live)",
};
const TASK_BANDS: Record<string, Record<string, [number, number]>> = {
  push: BANDS, push_push: BANDS2,
};

export default function Home() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const policyRef = useRef<PolicyRunner | null>(null);
  const episodeRef = useRef<Episode | null>(null);
  const runningRef = useRef(false);

  const [seedInput, setSeedInput] = useState("1234");
  const [band, setBand] = useState("B");
  const [task, setTask] = useState<"push" | "push_push">("push");
  const [arm, setArm] = useState("l1");
  const [dpFast, setDpFast] = useState(true);
  const [scene, setScene] = useState<AnyScene | null>(null);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("loading models…");
  const [manifest, setManifest] = useState<Manifest | null>(null);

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
                                       tk?: string) => {
    stop();
    const gen = (tk ?? task) === "push_push" ? generateScene2 : generateScene;
    const s = await gen(seedPath, b);
    setScene(s);
    const ep = new Episode(s);
    episodeRef.current = ep;
    policyRef.current?.reset();
    paint(ep);
    setStatus(`scene ${seedPath} — press Run`);
  }, [paint, stop]);

  useEffect(() => {
    const runner = new PolicyRunner();
    policyRef.current = runner;
    runner.loadManifest("/model").then((m) => {
      setManifest(m);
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
      setStatus(
        `[${runner.currentArm()}] t=${st.t}  |target−goal|=${st.dist.toFixed(1)}u` +
        `  ${ms.toFixed(0)}ms/step` +
        (st.done ? (st.success ? "  ✅ SUCCESS" : "  ⏱ timeout") : ""));
      if (st.done) break;
      const wait = Math.max(0, 100 - ms);
      await new Promise((r) => setTimeout(r, wait));
    }
    runningRef.current = false;
    setRunning(false);
  }, [paint]);

  const switchArm = useCallback((a: string) => {
    setArm(a);
    policyRef.current?.setArm(a);
    if (scene) loadScene(scene.seedPath, band);
  }, [band, loadScene, scene]);

  const switchTask = useCallback((tk: "push" | "push_push") => {
    setTask(tk);
    const armList = (manifest as unknown as
      { tasks?: Record<string, string[]> })?.tasks?.[tk] ?? ["l1"];
    const a = armList[0];
    setArm(a);
    setBand("B");
    policyRef.current?.setArm(a);
    loadScene(`web/${seedInput}/B/0`, "B", tk);
  }, [loadScene, manifest, seedInput]);

  const newRandom = useCallback(() => {
    const s = String(Math.floor(Math.random() * 1e9));
    setSeedInput(s);
    loadScene(`web/${s}/${band}/0`, band);
  }, [band, loadScene]);

  const info = manifest?.models[arm];

  return (
    <main style={{ fontFamily: "monospace", maxWidth: 620, margin: "2rem auto",
                   padding: "0 1rem" }}>
      <h1 style={{ fontSize: "1.3rem" }}>toy-wm — R1 policy viewer</h1>
      <p style={{ fontSize: "0.8rem", opacity: 0.75 }}>
        Scenes & rendering are byte-exact with the Python lab (PCG32 seed
        contract). Browser physics is <b>approximate</b> — the record of
        truth is the pymunk evaluation in the repo.
      </p>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap",
                    alignItems: "center", margin: "0.8rem 0" }}>
        <label>task <select value={task}
          onChange={(e) => switchTask(e.target.value as "push" | "push_push")}>
          <option value="push">R1 push</option>
          <option value="push_push">R2 push-push</option>
        </select></label>
        <label>arm <select value={arm}
          onChange={(e) => switchArm(e.target.value)}>
          {((manifest as unknown as
             { tasks?: Record<string, string[]> })?.tasks?.[task] ??
            ["l1"]).map((a) => <option key={a}>{a}</option>)}
        </select></label>
        <label>seed <input value={seedInput}
          onChange={(e) => setSeedInput(e.target.value)}
          style={{ width: 100 }} /></label>
        <label>band <select value={band}
          onChange={(e) => setBand(e.target.value)}>
          {Object.keys(TASK_BANDS[task]).map((b) =>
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
      </div>
      <p style={{ fontSize: "0.75rem", opacity: 0.8, margin: "0.3rem 0" }}>
        {ARM_BLURB[arm] ?? ""} {info ? `· held-out ${info.heldout}` : ""}
      </p>
      <canvas ref={canvasRef} width={512} height={512}
        style={{ width: "100%", imageRendering: "pixelated",
                 border: "1px solid #444" }} />
      <p style={{ fontSize: "0.85rem" }}>{status}</p>
      {manifest && (
        <p style={{ fontSize: "0.7rem", opacity: 0.6 }}>
          {arm}: {info?.ckpt} @ {manifest.code_git_sha?.slice(0, 8)} — push
          each colored object into its matching hollow marker. Same seed +
          same arm replays the same scene; switch arms to compare policies
          on an identical scene.
        </p>
      )}
    </main>
  );
}
