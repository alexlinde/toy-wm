/** The conversation's data, outside React: transcript entries, the run
 * status an instruction shows, and the message queue. Copy lives in
 * content.ts; the Viewer drives the turns (see its header comment). */

import { Pair, Route } from "../lib/lang";
import { LoopState, trackerForPairs } from "../lib/loop";
import { Scene4Spec } from "../lib/scenes4";
import { LANG } from "./content";

/** How a run ended: the loop's own ends (done; refused because it found
 * nothing to act on, or could not make sense of it; out of time), or the
 * page stopped it (a newer instruction replaced it; the user moved an
 * object and it restarted as a new run). */
export type RunEnd =
  | "done" | "none" | "malformed" | "timeout" | "replaced" | "moved";

/** The lab rule verdict (null fields: not decided / nothing to check). */
export interface Truth {
  delivered: boolean | null;
  /** the pairs checked, and whether they are the words' meaning */
  against: Pair[] | null;
  fromWords: boolean;
  /** the episode tracker fired during a run that timed out */
  heldDuringRun: boolean;
}

/** The live status of one run of the loop: an instruction, or its
 * restart after the user moved an object. */
export interface RunStatus {
  /** a language-model call for this run is in progress */
  thinking: boolean;
  /** the pair the policy is working on */
  current: Pair | null;
  /** every done call: its answer and whether it counted */
  checks: { yes: boolean; counted: boolean }[];
  end: RunEnd | null;
  truth: Truth | null;
  /** the user moved an object after it said done, before the lab rule
   * could be checked (the check is not made) */
  cut: boolean;
}

interface Said { id: number; text: string; words: string[] }

export type Entry =
  | (Said & { kind: "instruction";
              /** the grounding call's trace (null before it answers) */
              trace: string[] | null;
              /** grounded pairs; null before grounding or on a refusal */
              grounded: Pair[] | null;
              /** what the words mean on the frame it started on */
              meant: Pair[] | null;
              run: RunStatus })
  | (Said & { kind: "question"; trace: string[] | null;
              answer: string[] | null })
  /** text that was not run (unknown words, no instruction/question form) */
  | (Said & { kind: "notice"; notice: string })
  /** the user moved an object (dragged it), and the run that restarted
   * because of it (null: nothing was running) */
  | { kind: "moved"; id: number; obj: string; shape: string;
      run: RunStatus | null };

export function startingRun(): RunStatus {
  return { thinking: true, current: null, checks: [], end: null,
           truth: null, cut: false };
}

/** A run's status from its loop state. `meant` is what the words mean on
 * the frame the instruction started on (null: outside the grammar); the
 * verdict is checked against it, else against what the model understood. */
export function runStatusOf(st: LoopState, scene: Scene4Spec,
                            meant: Pair[] | null,
                            thinking: boolean): RunStatus {
  const checks = st.calls.filter((c) => c.kind === "done").map((c) => ({
    yes: c.answer.length === 1 && c.answer[0] === "yes",
    counted: !!c.counted }));
  const end: RunEnd | null = st.phase !== "ended" && st.phase !== "still"
    ? null
    : st.termination === "done" ? "done"
    : st.termination === "timeout" ? "timeout"
    : st.reason?.endsWith("_none") ? "none" : "malformed";
  const against = meant ?? st.grounded;
  const checkable = against !== null
    && trackerForPairs(scene, against) !== null;
  let truth: Truth | null = null;
  if (st.phase === "ended" && st.termination === "done") {
    truth = { delivered: checkable ? st.success : null,
              against: checkable ? against : null,
              fromWords: meant !== null, heldDuringRun: false };
  } else if (st.phase === "ended" && st.termination === "timeout") {
    const held = st.trackerFiredT >= 0;
    truth = { delivered: !checkable ? null : held ? null : false,
              against: checkable ? against : null,
              fromWords: meant !== null, heldDuringRun: held };
  }
  return { thinking, current: st.pair, checks, end, truth, cut: false };
}

/** A run the page stops before it ends keeps what it showed, marked as
 * stopped; a run that already ended keeps its end. */
export function stoppedRun(r: RunStatus, why: "replaced" | "moved"):
    RunStatus {
  return r.end !== null ? r : { ...r, thinking: false, end: why };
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
 * `say` list). Moved objects are not messages. */
export function conversationSays(entries: Entry[], queued: string[]):
    string[] {
  const sent = entries.flatMap((e) => e.kind === "moved" ? [] : [e.text]);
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
