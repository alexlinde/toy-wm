/** The conversation's data, outside React: transcript entries, the run
 * status an instruction shows, and the message queue. Copy lives in
 * content.ts; the Viewer drives the turns (see its header comment). */

import { Pair, Route } from "../lib/lang";
import {
  CallKind, CallRecord, LoopState, trackerForPairs,
} from "../lib/loop";
import { Scene4Spec } from "../lib/scenes4";
import { LANG } from "./content";

/** How a run ended: the loop's own ends (done; refused because it found
 * nothing to act on, because the stack asked for is not allowed, or
 * because it could not make sense of it; out of time), or the
 * page stopped it (a newer instruction replaced it; the user moved an
 * object and it restarted as a new run; the user took over the gripper). */
export type RunEnd =
  | "done" | "none" | "cannot" | "malformed" | "timeout" | "replaced"
  | "moved"
  | "tookOver";

/** The lab rule verdict at the end of a run. */
export interface Truth {
  /** null: not decided (a timeout during which the rule held) or nothing
   * to check */
  delivered: boolean | null;
  /** false: the pairs name something this scene does not contain */
  checkable: boolean;
  /** the episode tracker fired during a run that timed out */
  heldDuringRun: boolean;
}

/** One language-model call as the page shows it: its input (the frame
 * and the prompt tokens as sent) and its output (the reasoning trace and
 * the answer tokens as produced; null while the call is in progress). */
export interface Call {
  kind: CallKind | "question";
  /** the run's step it was made at (0 for a question) */
  t: number;
  frame: Uint8Array;
  prompt: string[];
  trace: string[] | null;
  answer: string[] | null;
}

/** A call the loop has asked for but not yet had answered. */
export interface Pending { kind: CallKind; t: number; frame: Uint8Array;
                           prompt: string[] }

/** The live status of one run of the loop: an instruction, or its
 * restart after the user moved an object. */
export interface RunStatus {
  /** every language-model call of the run in the order it was made,
   * the call in progress last (callsOf) */
  calls: Call[];
  /** grounded pairs; null before grounding or on a refusal */
  grounded: Pair[] | null;
  /** the pair the policy is working on */
  current: Pair | null;
  end: RunEnd | null;
  truth: Truth | null;
  /** the user moved an object or took over after it said done, before
   * the lab rule could be checked (the check is not made); null: not cut */
  cut: "moved" | "tookOver" | null;
}

interface Said { id: number; text: string; words: string[] }

export type Entry =
  | (Said & { kind: "instruction";
              /** what the words mean on the frame it started on */
              meant: Pair[] | null;
              run: RunStatus })
  | (Said & { kind: "question"; call: Call })
  /** text that was not run (unknown words, no instruction/question form) */
  | (Said & { kind: "notice"; notice: string })
  /** the user moved an object (dragged it), and the run that restarted
   * because of it (null: nothing was running) */
  | { kind: "moved"; id: number; obj: string; shape: string;
      run: RunStatus | null }
  /** the user took over the gripper to demonstrate `pair` */
  | { kind: "demo"; id: number; pair: Pair; end: DemoEnd | null };

/** How a demonstration ended: finished and saved, or discarded. */
export type DemoEnd =
  | { kind: "saved"; steps: number; verified: boolean | null;
      /** saved demonstrations now */
      count: number;
      /** in this browser's storage (false: kept for this visit only) */
      persisted: boolean }
  | { kind: "discarded" };

/** The verdict word of a saved demonstration (the run verdicts' words). */
export function demoVerdict(verified: boolean | null): Verdict {
  return verified === null ? "uncheckable"
    : verified ? "verified" : "notDelivered";
}

/** How a finished run's claim compares with the simulator: the one word
 * shown after its end line (null: nothing to say). */
export type Verdict = "verified" | "notDelivered" | "pending" | "cut"
  | "cutTookOver" | "uncheckable" | "lateDone";

export function verdictOf(r: RunStatus): Verdict | null {
  if (r.end === "done") {
    if (r.cut === "moved") return "cut";
    if (r.cut === "tookOver") return "cutTookOver";
    if (r.truth === null) return "pending";
    if (!r.truth.checkable) return "uncheckable";
    return r.truth.delivered ? "verified" : "notDelivered";
  }
  if (r.end === "timeout" && r.truth) {
    if (r.truth.heldDuringRun) return "lateDone";
    if (r.truth.delivered === false) return "notDelivered";
  }
  return null;
}

export function startingRun(): RunStatus {
  return { calls: [], grounded: null,
           current: null, end: null, truth: null, cut: null };
}

const callOf = (c: CallRecord): Call => ({
  kind: c.kind, t: c.t, frame: c.frame, prompt: c.prompt, trace: c.trace,
  answer: c.answer });

const pendingCall = (p: Pending): Call => ({ ...p, trace: null,
                                              answer: null });

/** Every call of a run, exactly as made and in order (grounding, each
 * what-now, every done check), then the call in progress if any. Nothing
 * is collapsed or replaced: the turn is a log of what was sent to the
 * language model and what came back. */
export function callsOf(calls: CallRecord[], pending: Pending | null):
    Call[] {
  const out = calls.map(callOf);
  if (pending) out.push(pendingCall(pending));
  return out;
}

/** A run's status from its loop state (and the call in progress, if
 * any). `meant` is what the words mean on the frame the instruction
 * started on (null: outside the grammar); the verdict is checked against
 * it, else against what the model understood. */
export function runStatusOf(st: LoopState, scene: Scene4Spec,
                            meant: Pair[] | null,
                            pending: Pending | null): RunStatus {
  const end: RunEnd | null = st.phase !== "ended" && st.phase !== "still"
    ? null
    : st.termination === "done" ? "done"
    : st.termination === "timeout" ? "timeout"
    : st.reason?.endsWith("_none") ? "none"
    : st.reason?.endsWith("_cannot") ? "cannot" : "malformed";
  const against = meant ?? st.grounded;
  const checkable = against !== null
    && trackerForPairs(scene, against) !== null;
  let truth: Truth | null = null;
  if (st.phase === "ended" && st.termination === "done") {
    truth = { delivered: checkable ? st.success : null, checkable,
              heldDuringRun: false };
  } else if (st.phase === "ended" && st.termination === "timeout") {
    const held = st.trackerFiredT >= 0;
    truth = { delivered: !checkable || held ? null : false, checkable,
              heldDuringRun: held };
  }
  return { calls: callsOf(st.calls, pending), grounded: st.grounded,
           current: st.pair, end,
           truth, cut: null };
}

/** A run the page stops before it ends keeps what it showed, marked as
 * stopped; a run that already ended keeps its end. */
export function stoppedRun(r: RunStatus,
                           why: "replaced" | "moved" | "tookOver"):
    RunStatus {
  return r.end !== null ? r : { ...r, end: why };
}

// ---- the message queue -------------------------------------------------------

/** A message waiting to be sent. `replay`: from an opened link, so it
 * waits until the current instruction has ended. */
export interface Queued { text: string; replay: boolean }

export function replayQueue(says: string[]): Queued[] {
  return says.map((text) => ({ text, replay: true }));
}

/** A typed message (or chip) goes last. The user has taken over, so a
 * link's messages not yet sent are dropped. */
export function enqueueTyped(q: Queued[], text: string): Queued[] {
  return [...q.filter((m) => !m.replay), { text, replay: false }];
}

/** The head of the queue may be sent now: always when no instruction is
 * running; a typed message also while one runs (it is sent at the next
 * step boundary), a replayed one only once it has ended. */
export function canSend(q: Queued[], running: boolean): boolean {
  return q.length > 0 && (!running || !q[0].replay);
}

/** The conversation's messages in order, sent then waiting (the URL's
 * `say` list). Moved objects and demonstrations are not messages. */
export function conversationSays(entries: Entry[], queued: string[]):
    string[] {
  const sent = entries.flatMap((e) =>
    e.kind === "moved" || e.kind === "demo" ? [] : [e.text]);
  return [...sent, ...queued];
}

/** What a message is: nothing to send (no words), a notice instead of a
 * run (unknown words; neither an instruction nor a question), or a
 * question / instruction for the language layer. */
export type MessageKind =
  | { kind: "empty" } | { kind: "notice"; notice: string }
  | { kind: "question" } | { kind: "instruction" };

export function messageKind(words: string[], route: Route,
                            unknown: string[]): MessageKind {
  if (words.length === 0 || route === "empty") return { kind: "empty" };
  if (unknown.length) {
    return { kind: "notice", notice: LANG.unknownWords(unknown) };
  }
  if (route === "question") return { kind: "question" };
  if (route === "instruction") return { kind: "instruction" };
  return { kind: "notice", notice: LANG.unrouted };
}
