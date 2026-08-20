# Web viewer — design note (instrument, not a rung)

**Date:** 2026-08-20 (user-directed at R1 close; pattern = toy-cot/web).
**What:** a static TypeScript site (Next.js + onnxruntime-web, Vercel)
that (a) creates a scene from a typed seed path or a random one,
(b) runs the current rung's policy fully client-side in a Web Worker,
(c) renders the episode live at 256px. Deployed to Vercel at the end of
each rung with that rung's exported model. The site is a VIEWER: the
record of truth stays Python/pymunk.

## Cross-language contracts (existing, exact)

- `web/src/lib/rng.ts` ↔ `toy_wm/world/rng.py` — PCG32 twin (copied
  from toy-cot, same initseq 54) + seed_from_path via WebCrypto SHA-256.
- `web/src/lib/scenes.ts` ↔ `toy_wm/world/scenes.py` — the pinned draw
  order + 0.25-u grids (amendment #3 exists for exactly this).
- `web/src/lib/raster.ts` ↔ `toy_wm/world/raster.py` — supersampled
  grid rasterizer, ported 1:1 so the ONNX model sees in-distribution
  64px obs; the same 256 buffer paints the canvas.

## The approximate part (declared, tolerance-gated)

- `web/src/lib/physics.ts` — pymunk does not run in a browser. A small
  bespoke integrator covers our narrow regime: kinematic circle
  effector (velocity over substeps), gravity, ground/wall contacts,
  block sliding with friction, ball roll with per-substep angular
  damping, grip latch. Fidelity is TUNED, not claimed: export golden
  pymunk trajectories (teacher + policy episodes) and gate the TS
  engine on tolerance tests (object endpoint within ~2 u, success/fail
  agreement on a fixture set). UI carries an "approximate physics"
  label. Divergences are viewer-quality issues, never findings.

## Model export

- `scripts/export_web.py` (house style, per toy-cot): wraps the
  checkpoint (trunk + head, normalization INSIDE the graph) into one
  ONNX: inputs obs_t/obs_tm1 uint8 [1,64,64,3] + proprio [1,4] raw →
  action chunk [1,16,3]. Torch↔onnxruntime parity gate (max |Δ| <
  1e-4 on fixture inputs) + regenerates web fixtures: RNG golden
  vectors, N byte-exact scenes, golden chunk outputs, golden pymunk
  trajectories. `npm test` (vitest) verifies the TS side against all
  of them.
- R1 ships the winning arm (l1_mini: single forward per replan). dp is
  exportable later (100-step loop) behind a "slow" toggle if wanted.
- Deploy: `npx vercel deploy --prod` from `web/`; needs user Vercel
  auth (login or VERCEL_TOKEN). Per-rung cadence recorded in each
  rung's close.

## Amendment log

| # | Date | Change |
|---|------|--------|
| 0 | 2026-08-20 | Founding note |
