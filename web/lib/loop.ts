/**
 * System 2 drives the policy: TS twin of the control logic of
 * toy_wm/lang/loop.py run_episode (its module docstring is the
 * specification), stepped incrementally so the page can draw between
 * steps.
 *
 *   t = 0    grounding(words) -> one or two pairs (`none`, `cannot` (a
 *            stack that is not allowed, R9 #44) or anything else that is
 *            not pairs: refusal; a pair's destination is a tile colour,
 *            `pedestal` or an object colour, on that object: the policy's
 *            DEST_OBJ); the pairs become the canonical
 *            instruction (canonicalPrompt); what_now(canonical) -> a pair
 *            (the policy's 2-id instruction), `done` (the still period) or
 *            `none` / `cannot` / malformed (refusal);
 *   every `cadence` control steps: done(`is <colour> on <dest>`) -> yes /
 *            no; after kDone consecutive yes the call counts and
 *            what_now(canonical) runs again (a different pair is a fresh
 *            plan, the same pair continues the current one);
 *   tMax control steps without `done` or a refusal: timeout.
 *   Still period after `done`: zero motion, grip command unchanged; a
 *   fresh truth tracker runs; success when it fires within
 *   STILL_CAP_FACTOR x holdSteps still steps, else a false done.
 *
 * The loop only maps System 2's closed-vocabulary answers to pairs by
 * table lookup; it never reads the user's words. Truth (the trackers) is
 * bookkeeping supplied by the caller and never reaches a model input.
 * `resume` (a page feature with no Python counterpart, used after the
 * user drags an object mid-run) starts a new run from what_now on an
 * already grounded instruction: parse once, as amendment #12 requires.
 *
 * A loop need not start at world time 0: the page runs each instruction
 * on the world as the previous one left it. Everything here is relative
 * to the loop's own start (t, the budget, both trackers, the done-check
 * cadence); the only thing carried in is `prevObs`, the observation one
 * control step before the start, so the policy sees the world's real
 * motion (see PolicyLow).
 */

import { PairsTracker, World } from "./episode";
import {
  Pair, System2Runner, canonicalPrompt, classifyGrounding, classifyWhatnow,
  donePrompt, pairIds, samePair,
} from "./lang";
import { slotsOf } from "./phrases";
import { PolicyRunner } from "./policy";
import { C } from "./scenes";
import { Scene4Spec, bindInstruction } from "./scenes4";

export const STILL_CAP_FACTOR = 2;

export type CallKind = "grounding" | "whatnow" | "done";

export interface Answer { trace: string[]; answer: string[] }

/** The language layer as the loop sees it: one frame + a prompt. */
export interface System2Like {
  ask(kind: CallKind, prompt: string[], frame: Uint8Array): Promise<Answer>;
}

/** The low level: a 2-id instruction (as a pair) and an action per step. */
export interface LowLevel {
  setPair(pair: Pair): void;
  act(frame: Uint8Array, proprio: Float32Array): Promise<ArrayLike<number>>;
}

/** Truth bookkeeping (eval/truth.py make_tracker): update after every
 * step with the engine; true once the hold is reached. */
export interface Tracker {
  update(eng: World["engine"]): boolean;
}

export type Termination = "done" | "refused" | "timeout";

export interface CallRecord {
  t: number;
  kind: CallKind;
  /** the observation the call was given (the page shows it) */
  frame: Uint8Array;
  prompt: string[];
  trace: string[];
  answer: string[];
  /** done calls: consecutive yes so far and whether this call counted */
  consecutiveYes?: number;
  counted?: boolean;
}

export interface LoopState {
  phase: "start" | "run" | "still" | "ended";
  t: number;
  tMax: number | null;
  grounded: Pair[] | null;
  canonical: string[] | null;
  pair: Pair | null;
  consec: number;
  termination: Termination | null;
  reason: string | null;
  stillSteps: number;
  /** the still-period tracker fired (system success) */
  success: boolean;
  /** first step the episode tracker fired (-1: never) */
  trackerFiredT: number;
  calls: CallRecord[];
  issues: { t: number; pair: Pair; freshPlan: boolean }[];
  /** actions applied, still period included */
  actions: number[][];
}

export interface LoopOptions {
  kDone: number;
  cadence: number;
  /** the time limit once grounding has answered (python: t_max, or
   * t_max_two_stage for two-instruction rows) */
  tMaxFor: (grounded: Pair[]) => number;
  /** a fresh truth tracker (the episode's from t = 0, and one more at the
   * declaration); null: nothing to check against */
  makeTracker: (grounded: Pair[] | null) => Tracker | null;
  /** the observation one control step before this loop starts (null: the
   * world is at rest, or was just moved by hand) */
  prevObs: Uint8Array | null;
  onCall?: (c: CallRecord, s: LoopState) => void;
}

export class SystemLoop {
  readonly world: World;
  readonly state: LoopState;
  private readonly s2: System2Like;
  private readonly low: LowLevel;
  private readonly opt: LoopOptions;
  private readonly words: string[] | null;
  private epTracker: Tracker | null = null;
  private hold: Tracker | null = null;
  private frame: Uint8Array | null = null;
  private prev: Uint8Array | null;
  private stillGrip = 0;

  /** words: the user's words (grounding first), or null with
   * `grounded` set to resume from what_now on that instruction. */
  constructor(world: World, s2: System2Like, low: LowLevel,
              words: string[] | null, grounded: Pair[] | null,
              opt: LoopOptions) {
    if (opt.kDone < 1 || opt.cadence < 1) {
      throw new Error(`kDone and cadence must be >= 1: ${opt.kDone}, `
                      + `${opt.cadence}`);
    }
    if ((words === null) === (grounded === null)) {
      throw new Error("SystemLoop: give the words or a grounded instruction");
    }
    this.world = world;
    this.s2 = s2;
    this.low = low;
    this.opt = opt;
    this.words = words;
    this.prev = opt.prevObs;
    this.state = {
      phase: "start", t: 0, tMax: null, grounded, pair: null,
      canonical: grounded ? canonicalPrompt(grounded) : null, consec: 0,
      termination: null, reason: null, stillSteps: 0, success: false,
      trackerFiredT: -1, calls: [], issues: [], actions: [],
    };
    if (grounded) this.state.tMax = opt.tMaxFor(grounded);
    this.epTracker = opt.makeTracker(grounded);
  }

  get ended(): boolean {
    return this.state.phase === "ended";
  }

  /** The observation one control step before the world's current state
   * (the one carried in until this loop has stepped the world). A loop
   * that follows this one on the same world starts from it. */
  get prevObs(): Uint8Array | null {
    return this.prev;
  }

  /** The next step makes a System 2 call (the t = 0 calls, or a control
   * step that lands on a cadence boundary). */
  get nextStepAsks(): boolean {
    const st = this.state;
    return st.phase === "start"
      || (st.phase === "run" && st.t < (st.tMax as number)
          && (st.t + 1) % this.opt.cadence === 0);
  }

  private record(c: CallRecord): void {
    this.state.calls.push(c);
    this.opt.onCall?.(c, this.state);
  }

  private end(term: Termination | null, reason: string | null): void {
    const st = this.state;
    if (term !== null) st.termination = term;
    if (reason !== null) st.reason = reason;
    st.phase = "ended";
  }

  private async askGrounding(frame: Uint8Array): Promise<void> {
    const st = this.state;
    const words = this.words as string[];
    const { trace, answer } = await this.s2.ask("grounding", words, frame);
    this.record({ t: st.t, kind: "grounding", frame, prompt: words, trace,
                  answer });
    const g = classifyGrounding(answer);
    if (g.kind !== "pairs") {
      st.termination = "refused";
      st.reason = `grounding_${g.kind}`;
      return;
    }
    st.grounded = g.pairs;
    st.canonical = canonicalPrompt(g.pairs);
    st.tMax = this.opt.tMaxFor(g.pairs);
    // the episode tracker only exists once there is something to check
    if (this.epTracker === null) this.epTracker = this.opt.makeTracker(g.pairs);
  }

  private async askWhatnow(frame: Uint8Array): Promise<void> {
    const st = this.state;
    const prompt = st.canonical as string[];
    const { trace, answer } = await this.s2.ask("whatnow", prompt, frame);
    this.record({ t: st.t, kind: "whatnow", frame, prompt, trace, answer });
    const w = classifyWhatnow(answer);
    if (w.kind === "done") st.termination = "done";
    else if (w.kind === "none" || w.kind === "cannot"
             || w.kind === "malformed") {
      st.termination = "refused";
      st.reason = `whatnow_${w.kind}`;
    } else {
      const fresh = !samePair(w.pair, st.pair);
      st.issues.push({ t: st.t, pair: w.pair, freshPlan: fresh });
      if (fresh) {
        this.low.setPair(w.pair);
        st.pair = w.pair;
      }
    }
    st.consec = 0;
  }

  private enterStill(): void {
    const st = this.state;
    const last = st.actions[st.actions.length - 1];
    this.stillGrip = last ? last[2] : (this.world.gripPrev ? 1 : 0);
    this.hold = this.opt.makeTracker(st.grounded);
    st.phase = "still";
  }

  /** After the t = 0 calls, or any control step: route on termination. */
  private settle(): void {
    const st = this.state;
    if (st.termination === "done") this.enterStill();
    else if (st.termination !== null) this.end(null, null);
  }

  /** Advance one unit: the t = 0 calls, one control step (with its
   * System 2 calls at a boundary) or one still step. */
  async step(): Promise<LoopState> {
    const st = this.state;
    if (st.phase === "ended") return st;
    if (st.phase === "start") {
      this.frame = this.world.renderObs();
      if (this.words !== null) await this.askGrounding(this.frame);
      if (st.termination === null) await this.askWhatnow(this.frame);
      st.phase = "run";
      this.settle();
      return st;
    }
    if (st.phase === "run") {
      if (st.t >= (st.tMax as number)) {
        this.end("timeout", null);
        return st;
      }
      const raw = await this.low.act(this.frame as Uint8Array,
                                     this.world.proprio());
      const a = [Math.max(-1, Math.min(1, raw[0])),
                 Math.max(-1, Math.min(1, raw[1])), raw[2]];
      st.actions.push(a);
      this.prev = this.frame;
      this.world.step(a);
      this.trackEpisode();
      st.t += 1;
      this.frame = this.world.renderObs();
      if (st.t % this.opt.cadence !== 0) return st;
      const pair = st.pair as Pair;
      const prompt = donePrompt(pair);
      const { trace, answer } = await this.s2.ask("done", prompt, this.frame);
      const yes = answer.length === 1 && answer[0] === "yes";
      st.consec = yes ? st.consec + 1 : 0;
      const counted = st.consec >= this.opt.kDone;
      this.record({ t: st.t, kind: "done", frame: this.frame, prompt, trace,
                    answer, consecutiveYes: st.consec, counted });
      if (counted) await this.askWhatnow(this.frame);
      this.settle();
      return st;
    }
    // still period
    const cap = STILL_CAP_FACTOR * C.holdSteps;
    const a = [0, 0, this.stillGrip];
    st.actions.push(a);
    this.prev = this.frame;
    this.world.step(a);
    const fired = this.hold !== null && this.hold.update(this.world.engine);
    this.trackEpisode();
    st.t += 1;
    st.stillSteps += 1;
    this.frame = this.world.renderObs();
    if (fired) {
      st.success = true;
      this.end(null, null);
    } else if (st.stillSteps >= cap) {
      this.end(null, null);
    }
    return st;
  }

  private trackEpisode(): void {
    const st = this.state;
    if (this.epTracker !== null && this.epTracker.update(this.world.engine)
        && st.trackerFiredT < 0) {
      st.trackerFiredT = st.t;
    }
  }

  /** Run to the end (tests, headless). */
  async run(): Promise<LoopState> {
    while (!this.ended) await this.step();
    return this.state;
  }
}

// ---- adapters ---------------------------------------------------------------

/** The time limit for a grounded instruction (loop.run_episode: t_max, or
 * t_max_two_stage with two pairs). */
export function tMaxForPairs(pairs: Pair[]): number {
  return pairs.length > 1 ? C.tMaxTwoStage : C.tMax;
}

/** The PAGE's time limit: twice the lab's per instruction (300 steps, 600
 * for two instructions; owner's decision 2026-11-23, R9 #54). The lab's
 * evaluations, and every figure the page states, use `tMaxForPairs`. */
export const PAGE_TIME_FACTOR = 2;
export function pageTMaxForPairs(pairs: Pair[]): number {
  return PAGE_TIME_FACTOR * tMaxForPairs(pairs);
}

/** make_tracker for pairs on a scene: each pair bound to its object and
 * goal slot (bindInstruction; a stack pair to "obj"), all held together
 * (PairsTracker); null if a pair names something the scene does not
 * contain or a stack it does not allow. */
export function trackerForPairs(s: Scene4Spec, pairs: Pair[]):
    PairsTracker | null {
  const bound = [];
  for (const p of pairs) {
    const sl = slotsOf(s, p);
    if (sl === null) return null;
    bound.push(bindInstruction(s, sl.objSlot, sl.goalSlot));
  }
  return new PairsTracker(bound);
}

/** System 2 over the exported graphs (loop.LearnedSystem2). */
export class RunnerSystem2 implements System2Like {
  readonly runner: System2Runner;
  /** wall-clock ms per call, for the page's readout */
  lastMs = 0;

  constructor(runner: System2Runner) {
    this.runner = runner;
  }

  async ask(_kind: CallKind, prompt: string[], frame: Uint8Array):
      Promise<Answer> {
    const p = await this.runner.predict(frame, prompt);
    this.lastMs = p.ms;
    return { trace: p.trace, answer: p.answer };
  }
}

/** The policy under the loop (loop.CheckpointLow): the first pair starts
 * a fresh episode runner (fixed noise seed, empty plan, `prev` as its
 * previous frame: null at rest, as at the lab's t = 0); a switch drops
 * the plan so the next act re-plans from the current observation under
 * the new instruction. */
export class PolicyLow implements LowLevel {
  private readonly runner: PolicyRunner;
  private readonly prev: Uint8Array | null;
  private instr: number[] | null = null;

  constructor(runner: PolicyRunner, prev: Uint8Array | null) {
    this.runner = runner;
    this.prev = prev;
  }

  setPair(pair: Pair): void {
    if (this.instr === null) this.runner.reset(this.prev);
    else this.runner.dropPlan();
    this.instr = pairIds(pair);
  }

  async act(frame: Uint8Array, proprio: Float32Array):
      Promise<ArrayLike<number>> {
    if (this.instr === null) throw new Error("PolicyLow: no pair issued");
    return this.runner.act(frame, proprio, this.instr);
  }
}
