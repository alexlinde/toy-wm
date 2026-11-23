import { describe, expect, it } from "vitest";
import { generateScene4 } from "../lib/scenes4";
import { LoopState } from "../lib/loop";
import {
  Entry, canSend, conversationSays, enqueueTyped, messageKind, replayQueue,
  callsOf, runStatusOf, startingRun, stoppedRun, verdictOf,
} from "../app/chat";
import { LANG } from "../app/content";
import { refusalOf } from "../lib/lang";
import { cfgFromQuery, queryFromCfg, seedPathFor } from "../app/tasks";

describe("the message queue", () => {
  it("a link's messages wait for the run; typed ones are sent at the "
     + "next step boundary", () => {
    const q = replayQueue(["put a", "where b"]);
    expect(canSend(q, false)).toBe(true);
    expect(canSend(q, true)).toBe(false);
    expect(canSend([], false)).toBe(false);
    const t = enqueueTyped([], "put c");
    expect(canSend(t, true)).toBe(true);
  });

  it("typing takes over from a replay: unsent link messages are dropped",
     () => {
    const q = enqueueTyped(replayQueue(["put a", "where b"]).slice(1), "x");
    expect(q).toEqual([{ text: "x", replay: false }]);
    expect(enqueueTyped(q, "y").map((m) => m.text)).toEqual(["x", "y"]);
  });

  it("the URL's messages: sent in order, moves and demonstrations "
     + "skipped, then waiting",
     () => {
    const run = startingRun();
    const es: Entry[] = [
      { kind: "instruction", id: 0, text: "Put the red one on the cyan tile.",
        words: [], meant: null, run },
      { kind: "moved", id: 1, obj: "red", shape: "ball", run },
      { kind: "moved", id: 4, obj: "red", shape: "ball", run: null },
      { kind: "question", id: 2, text: "where is the red ball", words: [],
        call: { kind: "question", t: 0, frame: new Uint8Array(0), prompt: [],
                trace: null, answer: null } },
      { kind: "notice", id: 3, text: "hello", words: ["hello"], notice: "" },
      { kind: "demo", id: 5, pair: ["red", "cyan"], end: null },
    ];
    const says = conversationSays(es, ["put the green ball on the pedestal"]);
    expect(says).toEqual(["Put the red one on the cyan tile.",
      "where is the red ball", "hello", "put the green ball on the pedestal"]);
    // and they round-trip through the link
    const q = queryFromCfg({ seed: "5", says });
    expect(cfgFromQuery(new URLSearchParams(q)).says).toEqual(says);
  });
});

describe("message kinds", () => {
  it("routes, notices for unknown words and unrouted text", () => {
    expect(messageKind([], "empty", [])).toEqual({ kind: "empty" });
    expect(messageKind(["put"], "instruction", [])).toEqual(
      { kind: "instruction" });
    expect(messageKind(["where"], "question", [])).toEqual(
      { kind: "question" });
    expect(messageKind(["put", "zz"], "instruction", ["zz"])).toEqual(
      { kind: "notice", notice: LANG.unknownWords(["zz"]) });
    expect(messageKind(["red"], "unrouted", [])).toEqual(
      { kind: "notice", notice: LANG.unrouted });
  });
});

function state(over: Partial<LoopState>): LoopState {
  return {
    phase: "run", t: 0, tMax: 120, grounded: [["pink", "cyan"]],
    canonical: null, pair: ["pink", "cyan"], consec: 0, termination: null,
    reason: null, stillSteps: 0, success: false, trackerFiredT: -1,
    calls: [], issues: [], actions: [], ...over,
  };
}

const F = new Uint8Array(3);
const rec = (t: number, kind: "grounding" | "whatnow" | "done",
             answer: string[], trace = ["tr", String(t)]) => ({
  t, kind, frame: F, prompt: ["p", kind], trace, answer });

const P = (pend: { kind: "grounding" | "whatnow" | "done"; t: number }) =>
  ({ ...pend, frame: F, prompt: ["p"] });
/** the log as (kind, step, answer) */
const log = (cs: ReturnType<typeof callsOf>) =>
  cs.map((c) => [c.kind, c.t, c.answer?.join(" ") ?? null]);

describe("the call log: every call, in order, nothing collapsed", () => {
  it("one-part run", () => {
    expect(log(callsOf([
      rec(0, "grounding", ["pink", "cyan"]), rec(0, "whatnow", ["pink", "cyan"]),
      rec(8, "done", ["no"]), rec(16, "done", ["yes"]), rec(24, "done", ["yes"]),
      rec(24, "whatnow", ["done"])], null))).toEqual([
      ["grounding", 0, "pink cyan"], ["whatnow", 0, "pink cyan"],
      ["done", 8, "no"], ["done", 16, "yes"], ["done", 24, "yes"],
      ["whatnow", 24, "done"]]);
  });

  it("two-part run: both pairs' checks, in order", () => {
    const cs = callsOf([
      rec(0, "grounding", ["green", "yellow", "then", "pink", "pedestal"]),
      rec(0, "whatnow", ["green", "yellow"]), rec(8, "done", ["no"]),
      rec(16, "done", ["yes"]), rec(24, "done", ["yes"]),
      rec(24, "whatnow", ["pink", "pedestal"]), rec(32, "done", ["yes"]),
      rec(40, "done", ["yes"]), rec(40, "whatnow", ["done"])], null);
    expect(cs.map((c) => c.kind)).toEqual(["grounding", "whatnow", "done",
      "done", "done", "whatnow", "done", "done", "whatnow"]);
    expect(cs.filter((c) => c.kind === "done").map((c) => c.t))
      .toEqual([8, 16, 24, 32, 40]);
  });

  it("a what-now naming the same pair again is shown again", () => {
    expect(log(callsOf([
      rec(0, "whatnow", ["pink", "cyan"]), rec(8, "done", ["yes"]),
      rec(16, "done", ["yes"]), rec(16, "whatnow", ["pink", "cyan"]),
      rec(24, "done", ["no"])], null))).toEqual([
      ["whatnow", 0, "pink cyan"], ["done", 8, "yes"], ["done", 16, "yes"],
      ["whatnow", 16, "pink cyan"], ["done", 24, "no"]]);
  });

  it("a call in progress comes last, input only", () => {
    const cs = callsOf([rec(0, "grounding", ["pink", "cyan"]),
                        rec(0, "whatnow", ["pink", "cyan"])],
                       P({ kind: "done", t: 8 }));
    expect(cs).toHaveLength(3);
    expect(cs[2]).toEqual({ kind: "done", t: 8, frame: F, prompt: ["p"],
                            trace: null, answer: null });
    expect(callsOf([], P({ kind: "grounding", t: 0 }))[0].answer).toBeNull();
  });

  it("a restarted run (no grounding) logs from its first what-now", () => {
    expect(log(callsOf([rec(0, "whatnow", ["pink", "cyan"]),
                        rec(8, "done", ["no"])], null))).toEqual([
      ["whatnow", 0, "pink cyan"], ["done", 8, "no"]]);
  });
});

describe("run status", () => {
  it("carries the call log, the call in progress last", async () => {
    const scene = await generateScene4(seedPathFor("35"));
    const st = state({ calls: [
      rec(0, "grounding", ["pink", "cyan"]), rec(0, "whatnow", ["pink", "cyan"]),
      rec(8, "done", ["no"])] });
    const r = runStatusOf(st, scene, [["pink", "cyan"]], P({ kind: "done", t: 16 }));
    expect(log(r.calls)).toEqual([["grounding", 0, "pink cyan"],
      ["whatnow", 0, "pink cyan"], ["done", 8, "no"], ["done", 16, null]]);
    expect(r.end).toBeNull();
    expect(r.truth).toBeNull();
  });

  it("ends and verdicts: done, timeout, refusal, nothing to check",
     async () => {
    const scene = await generateScene4(seedPathFor("35"));
    const meant: [string, string][] = [["pink", "cyan"]];
    const done = runStatusOf(state({ phase: "ended", termination: "done",
                                     success: true }), scene, meant, null);
    expect(done.end).toBe("done");
    expect(done.truth).toEqual({ delivered: true, checkable: true,
                                 heldDuringRun: false });
    const grounded = runStatusOf(state({ phase: "ended", termination: "done",
                                         success: false }), scene, null, null);
    expect(grounded.truth?.delivered).toBe(false);
    // scene 35 has no red object: nothing to check
    const absent = runStatusOf(state({ phase: "ended", termination: "done",
      grounded: [["red", "cyan"]] }), scene, null, null);
    expect(absent.truth).toEqual({ delivered: null, checkable: false,
                                   heldDuringRun: false });
    const held = runStatusOf(state({ phase: "ended", termination: "timeout",
                                     trackerFiredT: 40 }), scene, meant, null);
    expect(held.end).toBe("timeout");
    expect(held.truth?.heldDuringRun).toBe(true);
    expect(held.truth?.delivered).toBeNull();
    // the one-line verdict after the end line
    expect(verdictOf(done)).toBe("verified");
    expect(verdictOf(grounded)).toBe("notDelivered");
    expect(verdictOf(absent)).toBe("uncheckable");
    expect(verdictOf(held)).toBe("lateDone");
    const still = runStatusOf(state({ phase: "still", termination: "done" }),
                              scene, meant, null);
    expect(still.end).toBe("done");
    expect(verdictOf(still)).toBe("pending");
    expect(verdictOf({ ...still, cut: "moved" })).toBe("cut");
    expect(verdictOf({ ...still, cut: "tookOver" })).toBe("cutTookOver");
    expect(verdictOf(runStatusOf(state({ phase: "ended",
      termination: "timeout" }), scene, meant, null))).toBe("notDelivered");
    expect(verdictOf(startingRun())).toBeNull();
    const none = runStatusOf(state({ phase: "ended", termination: "refused",
      reason: "grounding_none", grounded: null, pair: null }), scene, null,
      null);
    expect(none.end).toBe("none");
    expect(none.truth).toBeNull();
    expect(none.grounded).toBeNull();    // a refused stack (R9 #44): its own end, no verdict
    for (const reason of ["grounding_cannot", "whatnow_cannot"]) {
      const c = runStatusOf(state({ phase: "ended", termination: "refused",
        reason, grounded: null, pair: null }), scene, null, null);
      expect(c.end).toBe("cannot");
      expect(verdictOf(c)).toBeNull();
    }
    expect(LANG.endCannot).toBe("Model: that can’t be done");
  });

  it("a refused stack: the model's reason and the rule in one line", () => {
    const r = refusalOf("red block at 20 . green ball at 40 . the red one "
      .concat("is red . the green ball is green . green is a ball .")
      .split(" "));
    expect(r?.reason).toBe("ball");
    expect(`${LANG.cannotSaid((r?.step ?? []).slice(0, -1).join(" "))} `
           + LANG.cannotWhy.ball).toBe("Its reason: “green is a ball”. "
      + "Nothing can rest on a ball; only a block has a flat top.");
    expect(refusalOf("red twice .".split(" "))?.reason).toBe("twice");
    expect(refusalOf("red not first .".split(" "))?.reason).toBe("order");
  });

  it("a stopped run keeps what it showed; an ended one keeps its end", () => {
    const r = { ...startingRun(),
                current: ["pink", "cyan"] as [string, string] };
    expect(stoppedRun(r, "replaced")).toEqual({ ...r, end: "replaced" });
    expect(stoppedRun(startingRun(), "moved").end).toBe("moved");
    expect(stoppedRun(startingRun(), "tookOver").end).toBe("tookOver");
    const ended = { ...r, end: "done" as const };
    expect(stoppedRun(ended, "moved")).toBe(ended);
  });
});
