import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Episode } from "../lib/episode";
import { PolicyRunner } from "../lib/policy";
import { downsampleToObs } from "../lib/raster";
import { generateScene6 } from "../lib/scenes6";

const fx = JSON.parse(readFileSync("fixtures/tf_episodes.json", "utf8"));

/** Lab TF episodes (the RL policy's recorded executed actions, replayed
 * in Python by scripts/export_web.py) driven through the TS Episode:
 * engine checkpoints strictly identical, the TF tracker's hold count
 * identical at EVERY step, success/timeout at the same step, and frames
 * (incl. gripped effector and stacked blocks) byte-exact. */
describe("TF1/TF2 tracker + engine + raster vs lab episodes", () => {
  for (const g of fx) {
    it(`${g.kind} ${g.seed_path}: T=${g.T} success=${g.success}`, async () => {
      const s = await generateScene6(g.kind, g.seed_path);
      const ep = new Episode(s);
      let t = 0;
      const stub = { act: async () => g.actions[t] as [number, number, number] };
      const state = () => {
        const out = [ep.engine.effX, ep.engine.effZ];
        for (const b of ep.engine.bodies) out.push(b.x, b.z, b.vx, b.vz);
        return out;
      };
      const frameAt = (key: string) => {
        const want = g.frames[key];
        if (!want) return;
        const obs = downsampleToObs(ep.render256());
        const golden = new Uint8Array(Buffer.from(want, "base64"));
        let diff = 0;
        for (let i = 0; i < obs.length; i++) if (obs[i] !== golden[i]) diff++;
        expect(diff, `frame t=${key}`).toBe(0);
      };
      expect(state()).toEqual(g.checks["0"]);
      frameAt("0");
      let st = ep.status;
      for (; t < g.T; ) {
        st = await ep.tick(stub as unknown as PolicyRunner);
        t += 1;
        const tr = ep.tracker as unknown as { holdCount(): number };
        if (tr.holdCount() !== g.holds[t - 1]) {
          throw new Error(`hold mismatch t=${t}: ${tr.holdCount()} vs ${g.holds[t - 1]}`);
        }
        const key = String(t);
        if (g.checks[key]) {
          const got = state();
          const want = g.checks[key] as number[];
          for (let i = 0; i < want.length; i++) {
            if (got[i] !== want[i]) {
              throw new Error(`t=${key} idx=${i}: got ${got[i]} want ${want[i]}`);
            }
          }
        }
        frameAt(key);
        if (st.done) break;
      }
      expect(t).toBe(g.T);
      expect(st.done).toBe(true);
      expect(st.success).toBe(g.success);
    });
  }
});
