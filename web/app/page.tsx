"use client";

/**
 * toy-wm web viewer, world v2 / R3 (design research/2026-08-21_r3_design.md
 * §8). Scenes, rendering AND physics are bit-exact contracts with the
 * Python lab (owned engine, PCG32 seeds). v1 models removed (user
 * directive). The united multi-task policies run all three families;
 * the token override reproduces the R3 delegation finding live.
 *
 * R6 section (research/2026-11-07_r6_design.md): frozen base vs
 * outcome-reward RL (edit actor + critic over 32 base draws) on identical
 * scenes, F1-F3, plus the teacher-free TF2 stack family.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { Episode } from "../lib/episode";
import { Manifest, PolicyRunner, RLDecision, TASK_NULL } from "../lib/policy";
import { BANDS, generateScene } from "../lib/scenes";
import { AnyScene, BANDS2, generateScene2 } from "../lib/scenes2";
import { BANDS3, generateScene3 } from "../lib/scenes3";
import { Goal4, bindInstruction, generateScene4 } from "../lib/scenes4";
import { BAND6, generateScene6 } from "../lib/scenes6";
import { HI } from "../lib/raster";

type Task = "push" | "push_push" | "pick_place" | "commanded_marker"
  | "tf2_stack";
type Section = "r3" | "r6";

const CELLS4 = ["o0_tile_a", "o0_tile_b", "o0_ped",
                "o1_tile_a", "o1_tile_b", "o1_ped"];

const SECTION_TASKS: Record<Section, Task[]> = {
  r3: ["push", "push_push", "pick_place", "commanded_marker"],
  r6: ["push", "push_push", "pick_place", "tf2_stack"],
};
const SECTION_LABEL: Record<Section, string> = {
  r3: "R3–R4.5 — imitation",
  r6: "R6 — outcome-reward RL",
};
// the lab's 8 heldout TF2 successes (seed 2): typed into the seed box
// they load that exact suite scene (the browser noise stream differs, so
// the outcome may too)
const TF2_LAB_WINS = [5, 7, 12, 14, 15, 18, 31, 32];

const ARM_BLURB: Record<string, string> = {
  dp: "united Diffusion Policy (one model, all 3 tasks) — DDIM-10 by default; untick fast for lab-faithful DDPM-100 (slow on phones)",
  l1: "united deterministic L1 head — matches dp at multi-task (R3), 3× cheaper to train",
  marker_ssm: "R4-form trunk (64% — position-only keypoints): watch it deliver the WRONG object with the marker in plain sight",
  marker_aux: "binding-SUPERVISED trunk (87%, R4.5): same data, +0.01M params of train-time scene-report — the wrong-object class is gone",
  r6_base: "A0: the frozen base alone — R3 token-free united Diffusion Policy, one DDIM-10 draw per replan",
  r6_rl: "A2: the SAME frozen base proposes 32 draws per replan; a β=0.1 edit actor nudges each; the critic (10-head target ensemble, min of a random pair) picks the best of 64; 8 steps execute",
  r6_base_tf2: "the frozen base of the TF2 seed (R3 token-free united dp, seed 2) — it never saw a stack",
  r6_rl_tf2: "A2-carry on TF2 (β=0.3, no demos, sparse success reward only) — seed 2, the one seed that acquired stacking",
};
const TASK_META: Record<Task, {
  label: string; bands: Record<string, [number, number]> | string[];
  goal: string; distLabel: string;
}> = {
  push: { label: "F1 push", bands: BANDS, distLabel: "|target−goal|",
          goal: "push the object into its hollow marker" },
  push_push: { label: "F2 push-push", bands: BANDS2,
               distLabel: "max |target−goal|",
               goal: "push BOTH objects into their markers (either order)" },
  pick_place: { label: "F3 pick-place", bands: BANDS3,
                distLabel: "|target−ped|",
                goal: "grip, carry and place the object ON the pedestal" },
  commanded_marker: { label: "F4 binding (R4.5)", bands: CELLS4,
                      distLabel: "|target−goal|",
                      goal: "deliver the COMMANDED object (see its marker) "
                        + "to its goal — tiles are pushed onto, the "
                        + "pedestal is placed onto" },
  tf2_stack: { label: "TF2 stack (teacher-free)", bands: [BAND6],
               distLabel: "|x₀−x₁|",
               goal: "stack one block on the other and let the tower "
                 + "settle (either order; no goal cue is drawn and no "
                 + "scripted teacher exists — success is a symmetric "
                 + "predicate)" },
};
const TOKEN_LABELS = ["push", "push-push", "pick", "NULL"];

export default function Home() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const policyRef = useRef<PolicyRunner | null>(null);
  const episodeRef = useRef<Episode | null>(null);
  const runningRef = useRef(false);

  const [section, setSection] = useState<Section>("r3");
  const [seedInput, setSeedInput] = useState("1234");
  const [band, setBand] = useState("B");   // doubles as the F4 instruction cell
  const [task, setTask] = useState<Task>("push");
  const [arm, setArm] = useState("dp");
  const [tokenOverride, setTokenOverride] = useState<number>(-1); // -1 = auto
  const [dpFast, setDpFast] = useState(true);
  const [scene, setScene] = useState<AnyScene | null>(null);
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("loading models…");
  const [decision, setDecision] = useState<RLDecision | null>(null);
  const [manifest, setManifest] = useState<Manifest | null>(null);

  const taskIdOf = useCallback((tk: Task, m: Manifest | null): number =>
    m?.task_ids?.[tk]
    ?? ({ push: 0, push_push: 1, pick_place: 2,
          commanded_marker: 0, tf2_stack: 0 } as Record<Task, number>)[tk], []);

  const armsFor = useCallback((sec: Section, tk: Task,
                               m: Manifest | null): string[] => {
    const table = sec === "r6" ? m?.r6_tasks : m?.tasks;
    return table?.[tk] ?? [];
  }, []);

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

  /** Load an arm's graphs on first use (lazy: the full model set is
   * ~50 MB), then select it. */
  const selectArm = useCallback(async (a: string) => {
    const runner = policyRef.current;
    if (!runner) return;
    if (!runner.isLoaded(a)) {
      setBusy(true);
      setStatus(`loading ${a} graphs…`);
      try {
        await runner.loadArm(a);
      } finally {
        setBusy(false);
      }
    }
    runner.setArm(a);
    setArm(a);
    setDecision(null);
  }, []);

  const seedPathFor = useCallback((seed: string, b: string, tk: Task) =>
    // TF2: a full seed path (e.g. a lab suite scene) is used verbatim
    tk === "tf2_stack" && seed.includes("/") ? seed : `web/${seed}/${b}/0`,
  []);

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
    } else if (t === "tf2_stack") {
      s = await generateScene6("tf2", seedPath);
    } else {
      const gen = t === "push_push" ? generateScene2
        : t === "pick_place" ? generateScene3 : generateScene;
      s = await gen(seedPath, b);
    }
    setScene(s);
    const ep = new Episode(s);
    episodeRef.current = ep;
    policyRef.current?.reset();
    setDecision(null);
    applyToken(t, tokenOverride);
    paint(ep);
    setStatus(`scene ${seedPath} — press Run`);
  }, [applyToken, paint, stop, task, tokenOverride]);

  useEffect(() => {
    const runner = new PolicyRunner();
    policyRef.current = runner;
    runner.loadManifest("/model").then(async (m) => {
      setManifest(m);
      const firstArm = m.tasks?.push?.[0] ?? Object.keys(m.models)[0];
      await runner.loadArm(firstArm);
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
      if (runner.lastDecision) setDecision({ ...runner.lastDecision });
      setStatus(
        `[${runner.currentArm()}]${tokNote} t=${st.t}` +
        `  ${TASK_META[task].distLabel}=${st.dist.toFixed(1)}u` +
        `  ${ms.toFixed(0)}ms/step` +
        (st.done ? (st.success ? "  ✅ SUCCESS" : "  ⏱ timeout") : ""));
      if (st.done) break;
      const wait = Math.max(0, 100 - ms);
      await new Promise((r) => setTimeout(r, wait));
    }
    runningRef.current = false;
    setRunning(false);
  }, [paint, task, tokenOverride]);

  const switchArm = useCallback(async (a: string) => {
    stop();
    await selectArm(a);
    if (scene) loadScene(scene.seedPath, band);
  }, [band, loadScene, scene, selectArm, stop]);

  const switchTask = useCallback(async (tk: Task, sec?: Section) => {
    stop();
    const s = sec ?? section;
    setTask(tk);
    const b0 = tk === "commanded_marker" ? "o0_tile_a"
      : tk === "tf2_stack" ? BAND6 : "B";
    setBand(b0);
    setTokenOverride(-1);
    const list = armsFor(s, tk, manifest);
    if (list.length && !list.includes(policyRef.current?.currentArm() ?? "")) {
      // R6 opens on the RL arm (switch to the base to compare on the
      // identical scene); R3-R4.5 keeps its first-listed arm
      const pick = s === "r6" ? list[list.length - 1] : list[0];
      await selectArm(pick);
    }
    loadScene(seedPathFor(seedInput, b0, tk), b0, tk);
  }, [armsFor, loadScene, manifest, section, seedInput, seedPathFor,
      selectArm, stop]);

  const switchSection = useCallback((sec: Section) => {
    setSection(sec);
    switchTask(sec === "r6" ? "push_push" : "push", sec);
  }, [switchTask]);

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
  const armList = armsFor(section, task, manifest);
  const isRL = info?.kind === "rl";
  // R3-R4.5 controls exactly as before; R6 arms are token-free
  const showToken = section === "r3";
  const showFast = arm.includes("dp")
    || (section === "r6" && info?.kind === "ddpm");

  return (
    <main style={{ fontFamily: "monospace", maxWidth: 620, margin: "2rem auto",
                   padding: "0 1rem" }}>
      <h1 style={{ fontSize: "1.3rem" }}>toy-wm — policy viewer (R3–R6)</h1>
      <p style={{ fontSize: "0.8rem", opacity: 0.75 }}>
        Scenes, rendering <b>and physics</b> are bit-exact with the Python
        lab (owned engine v2, PCG32 seed contract). Policy rollouts can
        diverge from the lab at NN-inference float level (~1e-6/call) at
        contact bifurcations — physics replay of identical actions cannot.
      </p>
      <div role="tablist" style={{ display: "flex", gap: 6, margin: "0.6rem 0" }}>
        {(Object.keys(SECTION_LABEL) as Section[]).map((sec) => (
          <button key={sec} role="tab" aria-selected={section === sec}
            disabled={busy}
            onClick={() => section !== sec && switchSection(sec)}
            style={{ fontFamily: "monospace", padding: "0.3rem 0.6rem",
                     fontWeight: section === sec ? 700 : 400,
                     border: section === sec ? "2px solid #888"
                       : "1px solid #555" }}>
            {SECTION_LABEL[sec]}
          </button>
        ))}
      </div>
      {section === "r6" && (
        <div style={{ fontSize: "0.75rem", opacity: 0.85,
                      borderLeft: "3px solid #6a6", paddingLeft: "0.6rem",
                      margin: "0.4rem 0" }}>
          <p style={{ margin: "0.3rem 0" }}>
            <b>Outcome-reward RL on a frozen imitation base</b> (R6, closed
            2026-11-07). Reward was only the sparse success predicate. The
            base never changes; the RL arm learns a critic and a small edit
            actor around it. Held-out F2: base 66 → RL 87 /108 (half the
            gap to the teacher closed, p = 0.0025), F1/F3 unchanged. Same
            seed + switch arm = the identical scene.
          </p>
          <p style={{ margin: "0.3rem 0", opacity: 0.8 }}>
            Browser compute: one RL replan = 10 batched denoiser calls over
            32 draws + one critic call, every 8 steps (expect a pause there
            on phones). The draw noise and head pair use the browser&apos;s own
            RNG, so per-scene outcomes differ from the lab census; the
            held-out numbers are the lab&apos;s.
          </p>
        </div>
      )}
      {section === "r6" && task === "tf2_stack" && (
        <p style={{ fontSize: "0.75rem", color: "#c60", margin: "0.4rem 0" }}>
          1 of 3 seeds acquired TF2 (8/36 heldout); this is that seed — the
          other two seeds and TF1 stayed at ~0. Base 0/108. This panel
          deliberately departs from the median-seed rule every other panel
          follows. Acquisition happened only where the base had a foothold
          (highest base rate, 3.6%), and the TF2 carry runs forgot their F2
          gains (pooled 87 → 63). The lab&apos;s wins on this seed are suite
          scenes — type e.g. <code>suite/tf2_heldout_v1/T/{TF2_LAB_WINS[0]}</code>{" "}
          in the seed box and Load seed (others: …/T/
          {TF2_LAB_WINS.slice(1).join(", ")}); the browser&apos;s own noise
          stream stacks on some of them, not all.
        </p>
      )}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap",
                    alignItems: "center", margin: "0.8rem 0" }}>
        <label>task <select value={task} disabled={busy}
          onChange={(e) => switchTask(e.target.value as Task)}>
          {SECTION_TASKS[section].map((t) =>
            <option key={t} value={t}>{TASK_META[t].label}</option>)}
        </select></label>
        <label>arm <select value={arm} disabled={busy}
          onChange={(e) => switchArm(e.target.value)}>
          {armList.map((a) => <option key={a}>{a}</option>)}
        </select></label>
        <label>seed <input value={seedInput}
          onChange={(e) => setSeedInput(e.target.value)}
          style={{ width: task === "tf2_stack" ? 190 : 100 }} /></label>
        <label>band <select value={band}
          onChange={(e) => setBand(e.target.value)}>
          {(Array.isArray(TASK_META[task].bands)
            ? TASK_META[task].bands as string[]
            : Object.keys(TASK_META[task].bands)).map((b) =>
            <option key={b}>{b}</option>)}
        </select></label>
        <button disabled={busy}
          onClick={() => loadScene(seedPathFor(seedInput, band, task), band)}>
          Load seed</button>
        <button onClick={newRandom} disabled={busy}>New random</button>
        <button onClick={running ? stop : run}
          disabled={!scene || busy}>{running ? "Pause" : "Run"}</button>
        <button onClick={() => scene && loadScene(scene.seedPath, band)}
          disabled={!scene || busy}>Reset</button>
        {showFast && (
          <label style={{ fontSize: "0.8rem" }}>
            <input type="checkbox" checked={dpFast}
              onChange={(e) => {
                setDpFast(e.target.checked);
                if (policyRef.current)
                  policyRef.current.ddimSteps = e.target.checked ? 10 : 0;
              }} /> fast (DDIM-10)
          </label>
        )}
        {showToken && (
          <label style={{ fontSize: "0.8rem" }}>token <select
            value={tokenOverride}
            onChange={(e) => switchToken(Number(e.target.value))}>
            <option value={-1}>auto</option>
            {[0, 1, 2, TASK_NULL].map((v) =>
              <option key={v} value={v}>{TOKEN_LABELS[v]}</option>)}
          </select></label>
        )}
      </div>
      <p style={{ fontSize: "0.75rem", opacity: 0.8, margin: "0.3rem 0" }}>
        {ARM_BLURB[arm] ?? ""} {info ? `· held-out ${info.heldout}` : ""}
      </p>
      {section === "r6" && info?.kind === "ddpm" && !dpFast && (
        <p style={{ fontSize: "0.75rem", color: "#c60", margin: "0.3rem 0" }}>
          DDPM-100 selected: the R6 numbers are for DDIM-10 (G-DDIM adopted).
        </p>
      )}
      {showToken && tokenOverride >= 0 && (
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
      {isRL && (
        <p style={{ fontSize: "0.75rem", opacity: 0.85, margin: "0.2rem 0" }}>
          {decision
            ? <>replan #{decision.replan}: picked {decision.fromEdit
                ? <b>an EDITED draw</b> : "an unedited base draw"}{" "}
                (#{decision.fromEdit ? decision.idx - (info?.n_draws ?? 0)
                  : decision.idx} of {info?.n_draws}) · Q={decision.q.toFixed(3)}
                {" "}· best base {decision.bestBaseQ.toFixed(3)} · best edited{" "}
                {decision.bestEditQ.toFixed(3)} · heads {decision.pair[0]},
                {decision.pair[1]} · {decision.ms.toFixed(0)} ms</>
            : <>critic readout appears after the first replan (Q = min-2
                target-ensemble value of the chosen 8-step window; the
                success reward is 1, γ = 0.99)</>}
        </p>
      )}
      {manifest && (
        <p style={{ fontSize: "0.7rem", opacity: 0.6 }}>
          {arm}: {isRL
            ? `${info?.run}/${info?.ckpt} (${info?.step} env steps; base ${info?.base_run}/${info?.base_ckpt}; N=${info?.n_draws}, β=${info?.beta}, ${info?.n_heads} heads)`
            : info?.ckpt} @ {manifest.code_git_sha?.slice(0, 8)} —{" "}
          {TASK_META[task].goal}. Same seed + same arm replays the same
          scene; switch arms{section === "r3" ? " or tokens" : ""} to
          compare on an identical scene.
        </p>
      )}
    </main>
  );
}
