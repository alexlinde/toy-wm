import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { World } from "../lib/episode";
import { Pair } from "../lib/lang";
import {
  Answer, PolicyLow, SystemLoop, System2Like, tMaxForPairs, trackerForPairs,
} from "../lib/loop";
import { Manifest, PolicyRunner, instrMismatch } from "../lib/policy";
import { OBJ_COLOR_NAMES, Scene4Spec, generateScene4 } from "../lib/scenes4";
import { seedPathFor } from "../app/tasks";

// The loop and the policy's instruction ids for a stack (R9 #44): a stack
// pair reaches the policy as [object colour id, DEST_OBJ = 5]; `cannot`
// ends the run as a refusal, from grounding or from what now. Stub
// System 2 and stub policy runner (no model involved).

async function stackScene(): Promise<{ s: Scene4Spec; t: string; b: string }> {
  for (let i = 0; i < 50; i++) {
    const s = await generateScene4(seedPathFor(String(i)));
    const bi = s.objects.findIndex((o) => o.shape === "block");
    if (bi >= 0) {
      return { s, t: OBJ_COLOR_NAMES[s.objects[1 - bi].colorIdx],
               b: OBJ_COLOR_NAMES[s.objects[bi].colorIdx] };
    }
  }
  throw new Error("no scene with a block");
}

function stubS2(answers: Record<string, string[]>, trace: string[]):
    System2Like {
  return {
    async ask(kind): Promise<Answer> {
      return { trace: kind === "done" ? [] : trace, answer: answers[kind] };
    },
  };
}

const opts = (s: Scene4Spec) => ({
  kDone: 2, cadence: 8, tMaxFor: tMaxForPairs, prevObs: null,
  makeTracker: (g: Pair[] | null) => g ? trackerForPairs(s, g) : null,
});

describe("a stack instruction through the loop", () => {
  it("the pair `<colour> <colour>` reaches the policy as [colour, 5]",
     async () => {
    const { s, t, b } = await stackScene();
    const instrs: number[][] = [];
    const runner = {
      reset() {}, dropPlan() {},
      async act(_f: Uint8Array, _p: Float32Array, instr: number[]) {
        instrs.push(instr);
        return [0, 0, 0];
      },
    } as unknown as PolicyRunner;
    const loop = new SystemLoop(new World(s),
      stubS2({ grounding: [t, b], whatnow: [t, b], done: ["no"] }, []),
      new PolicyLow(runner, null), ["put", "it", "on", "it"], null, opts(s));
    await loop.step();
    expect(loop.state.grounded).toEqual([[t, b]]);
    expect(loop.state.canonical).toEqual([t, "on", b]);
    await loop.step();
    expect(instrs[0]).toEqual([OBJ_COLOR_NAMES.indexOf(t as never), 5]);
    expect(trackerForPairs(s, [[t, b]])).not.toBeNull();
    // the other way round is a stack on a non-block when that is a ball
    if (s.objects.some((o) => o.shape === "ball")) {
      expect(trackerForPairs(s, [[b, t]])).toBeNull();
    }
  });

  for (const kind of ["grounding", "whatnow"] as const) {
    it(`\`cannot\` at ${kind} refuses`, async () => {
      const { s, t, b } = await stackScene();
      const answers = kind === "grounding"
        ? { grounding: ["cannot"], whatnow: ["done"], done: ["no"] }
        : { grounding: [t, b], whatnow: ["cannot"], done: ["no"] };
      const low = { setPair() {}, async act() { return [0, 0, 0]; } };
      const loop = new SystemLoop(new World(s),
        stubS2(answers, [t, "twice", "."]), low, ["put", "x"], null, opts(s));
      await loop.run();
      expect(loop.state.termination).toBe("refused");
      expect(loop.state.reason).toBe(`${kind}_cannot`);
      expect(loop.state.t).toBe(0);
    });
  }
});

describe("the policy manifest declares the destination table", () => {
  const shipped: Manifest = JSON.parse(
    readFileSync("public/model/manifest.json", "utf8"));
  const stackReady: Manifest = { ...shipped, instr: {
    ...shipped.instr, dest_names: ["yellow", "magenta", "cyan", "brown",
                                   "ped", "obj"],
    dest_null: 6, n_dest_ids: 7 } };
  it("7 rows with obj and NULL 6 are accepted", () => {
    expect(instrMismatch(stackReady)).toBeNull();
  });
  it("a 6-row policy, a missing n_dest_ids or a wrong count is refused",
     () => {
    const six = { ...stackReady, instr: { ...stackReady.instr,
      dest_names: stackReady.instr.dest_names.slice(0, 5), dest_null: 5,
      n_dest_ids: 6 } };
    expect(instrMismatch(six)).toMatch(/destinations/);
    const noRows = { ...stackReady, instr: { ...stackReady.instr,
                                             n_dest_ids: undefined } };
    expect(instrMismatch(noRows)).toMatch(/n_dest_ids/);
    const wrong = { ...stackReady, instr: { ...stackReady.instr,
                                            n_dest_ids: 6 } };
    expect(instrMismatch(wrong)).toMatch(/6 rows/);
    const r = new PolicyRunner();
    expect(() => r.useManifest(six, "x")).toThrow(/does not match/);
    expect(() => r.useManifest(stackReady, "x")).not.toThrow();
  });
});

describe("the page's time limit", () => {
  it("is twice the lab's: 300 steps, 600 for two instructions", async () => {
    const { pageTMaxForPairs } = await import("../lib/loop");
    const one: Pair[] = [["red", "cyan"]];
    const two: Pair[] = [["red", "cyan"], ["green", "pedestal"]];
    expect(tMaxForPairs(one)).toBe(150);
    expect(tMaxForPairs(two)).toBe(300);
    expect(pageTMaxForPairs(one)).toBe(300);
    expect(pageTMaxForPairs(two)).toBe(600);
  });
});
