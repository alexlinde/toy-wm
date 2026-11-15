"use client";

import { Pair, isPair, pairIds } from "../../lib/lang";
import { isHeldout } from "../../lib/scenes4";
import { LANG, pairText } from "../content";
import styles from "./viewer.module.css";

/** What the language-layer panel shows; built by the Viewer from the
 * loop's state (lib/loop.ts) or a question's answer. */
export interface LangView {
  mode: "instruction" | "question";
  /** the words System 2 read */
  words: string[];
  /** a call is in progress */
  thinking: boolean;
  /** grounding (instructions) or the question's trace */
  trace: string[] | null;
  /** grounded pairs; null before grounding or on a refusal */
  grounded: Pair[] | null;
  /** the pair the policy is working on */
  current: Pair | null;
  /** every done call: its answer and whether it counted */
  checks: { yes: boolean; counted: boolean }[];
  /** the loop's end: done / refused (none or malformed) / timeout */
  end: "done" | "none" | "malformed" | "timeout" | null;
  /** the question's answer words */
  answer: string[] | null;
  /** the lab rule verdict (null: not decided yet / nothing to check) */
  truth: {
    delivered: boolean | null;
    /** the pairs checked, and whether they are the words' meaning */
    against: Pair[] | null;
    fromWords: boolean;
    /** the episode tracker fired during a run that timed out */
    heldDuringRun: boolean;
  } | null;
  /** what the words mean in this scene (null: unknown) */
  meant: Pair[] | null;
}

const fmtPairs = (ps: Pair[]) =>
  ps.map(([o, d]) => pairText(o, d)).join(", then ");

const samePairs = (a: Pair[], b: Pair[]) => a.length === b.length
  && a.every((p, i) => p[0] === b[i][0] && p[1] === b[i][1]);

export function heldoutIn(ps: Pair[] | null): boolean {
  return (ps ?? []).some((p) => isPair(p[0], p[1]) && isHeldout(pairIds(p)));
}

export default function LangPanel({ v }: { v: LangView }) {
  const endText = v.end === "done" ? LANG.endDone
    : v.end === "none" ? LANG.endNone
    : v.end === "malformed" ? LANG.endMalformed
    : v.end === "timeout" ? LANG.endTimeout : null;
  return (
    <section className={styles.lang} aria-labelledby="lang-h">
      <h2 id="lang-h" className={styles.h2}>{LANG.panelTitle}</h2>
      <p className={styles.small}>
        {LANG.readAs}: <span className={styles.mono}>{v.words.join(" ")}</span>
      </p>

      {v.mode === "instruction" && (
        <>
          <p>
            <span className={styles.langKey}>{LANG.understood}</span>{" "}
            {v.grounded ? <b>{fmtPairs(v.grounded)}</b>
              : v.thinking ? LANG.thinking : LANG.understoodNone}
          </p>
          {heldoutIn(v.grounded) && (
            <p className={styles.heldout} title={LANG.heldoutHint}>
              {LANG.heldout}</p>)}
          {v.trace && (
            <details className={styles.trace}>
              <summary>{LANG.trace}</summary>
              <p className={styles.mono}>{v.trace.join(" ")}</p>
            </details>)}
          {v.current && v.end === null && (
            <p aria-live="polite">
              {LANG.working(pairText(v.current[0], v.current[1]))}</p>)}
          {v.checks.length > 0 && (
            <div className={styles.checks}>
              <span className={styles.langKey}>{LANG.doneChecks}</span>
              <ol className={styles.checkList} title={LANG.doneCheckHint}>
                {v.checks.map((c, i) => (
                  <li key={i} className={`${styles.check1} ${c.yes
                    ? styles.checkYes : styles.checkNo} ${c.counted
                    ? styles.checkCounted : ""}`}
                    aria-label={c.yes ? LANG.doneCheckYes : LANG.doneCheckNo}
                  />))}
              </ol>
            </div>)}
          {endText && (
            <p className={styles.langEnd} role="status">{endText}</p>)}
          {v.truth && (
            <div className={styles.truth}>
              <span className={styles.langKey}>{LANG.truthTitle}</span>
              {v.truth.delivered !== null ? (
                <p className={v.truth.delivered ? styles.truthYes
                  : styles.truthNo}><b>
                  {LANG.truthDelivered(v.truth.delivered)}</b></p>
              ) : v.truth.against === null ? (
                <p>{LANG.truthNoCheck}</p>
              ) : null}
              {v.truth.heldDuringRun && <p>{LANG.truthTimeoutDone}</p>}
              {v.truth.against && (
                <p className={styles.small}>{v.truth.fromWords
                  ? LANG.truthAgainst(fmtPairs(v.truth.against))
                  : LANG.truthAgainstGrounded}</p>)}
              {v.meant && v.grounded && !samePairs(v.meant, v.grounded) && (
                <p className={styles.notice}>
                  {LANG.truthMismatch(fmtPairs(v.meant),
                                      fmtPairs(v.grounded))}</p>)}
              <p className={styles.small}>{LANG.truthHint}</p>
            </div>)}
        </>
      )}

      {v.mode === "question" && (
        <>
          <p>
            <span className={styles.langKey}>{LANG.answer}</span>{" "}
            {v.answer ? <b>{v.answer.join(" ")}</b> : LANG.thinking}
          </p>
          {v.trace && (
            <details className={styles.trace}>
              <summary>{LANG.trace}</summary>
              <p className={styles.mono}>{v.trace.join(" ")}</p>
            </details>)}
          <p className={styles.small}>{LANG.questionNoRun}</p>
        </>
      )}
    </section>
  );
}
