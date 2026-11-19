import { describe, expect, it } from "vitest";
import { generateScene4 } from "../lib/scenes4";
import { LoopState } from "../lib/loop";
import {
  Entry, canSend, conversationSays, enqueueTyped, messageKind, replayQueue,
  runStatusOf, startingRun, stoppedRun,
} from "../app/chat";
import { LANG } from "../app/content";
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

  it("the URL's messages: sent in order, moves skipped, then waiting",
     () => {
    const run = startingRun();
    const es: Entry[] = [
      { kind: "instruction", id: 0, text: "Put the red one on the cyan tile.",
        words: [], trace: null, grounded: null, meant: null, run },
      { kind: "moved", id: 1, obj: "red", shape: "ball", run },
      { kind: "moved", id: 4, obj: "red", shape: "ball", run: null },
      { kind: "question", id: 2, text: "where is the red ball", words: [],
        trace: null, answer: null },
      { kind: "notice", id: 3, text: "hello", words: ["hello"], notice: "" },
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

describe("run status", () => {
  it("live, done (checked against the words), timeout, refusal", async () => {
    const scene = await generateScene4(seedPathFor("35"));
    const meant: [string, string][] = [["pink", "cyan"]];
    const live = runStatusOf(state({ calls: [
      { t: 8, kind: "done", prompt: [], trace: [], answer: ["no"],
        consecutiveYes: 0, counted: false },
      { t: 16, kind: "done", prompt: [], trace: [], answer: ["yes"],
        consecutiveYes: 1, counted: false }] }), scene, meant, false);
    expect(live.end).toBeNull();
    expect(live.checks).toEqual([{ yes: false, counted: false },
                                 { yes: true, counted: false }]);
    expect(live.truth).toBeNull();
    const done = runStatusOf(state({ phase: "ended", termination: "done",
                                     success: true }), scene, meant, false);
    expect(done.end).toBe("done");
    expect(done.truth).toEqual({ delivered: true, against: meant,
                                 fromWords: true, heldDuringRun: false });
    const grounded = runStatusOf(state({ phase: "ended", termination: "done",
                                         success: false }), scene, null, false);
    expect(grounded.truth?.fromWords).toBe(false);
    expect(grounded.truth?.delivered).toBe(false);
    const held = runStatusOf(state({ phase: "ended", termination: "timeout",
                                     trackerFiredT: 40 }), scene, meant, false);
    expect(held.end).toBe("timeout");
    expect(held.truth?.heldDuringRun).toBe(true);
    expect(held.truth?.delivered).toBeNull();
    const none = runStatusOf(state({ phase: "ended", termination: "refused",
      reason: "grounding_none", grounded: null, pair: null }), scene, null,
      false);
    expect(none.end).toBe("none");
    expect(none.truth).toBeNull();
  });

  it("a stopped run keeps what it showed; an ended one keeps its end", () => {
    const r = { ...startingRun(), thinking: false,
                current: ["pink", "cyan"] as [string, string] };
    expect(stoppedRun(r, "replaced")).toEqual({ ...r, end: "replaced" });
    expect(stoppedRun(startingRun(), "moved").thinking).toBe(false);
    const ended = { ...r, end: "done" as const };
    expect(stoppedRun(ended, "moved")).toBe(ended);
  });
});
