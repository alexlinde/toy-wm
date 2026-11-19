"use client";

import { useEffect, useRef } from "react";
import { Pair, isPair, pairIds } from "../../lib/lang";
import { Chip } from "../../lib/phrases";
import { isHeldout } from "../../lib/scenes4";
import { Entry, RunEnd, RunStatus } from "../chat";
import { LANG, pairText } from "../content";
import styles from "./viewer.module.css";

/** The conversation with the language layer (layout after toy-cot's
 * ChatLog): a scrolling transcript, then the example chips and the text
 * box. Each message shows the words as the model read them, its
 * reasoning (the call's trace) and its response; an instruction's
 * response follows its run live. Presentational only: the Viewer owns
 * the turns. */

const fmtPairs = (ps: Pair[]) =>
  ps.map(([o, d]) => pairText(o, d)).join(", then ");

const samePairs = (a: Pair[], b: Pair[]) => a.length === b.length
  && a.every((p, i) => p[0] === b[i][0] && p[1] === b[i][1]);

function heldoutIn(ps: Pair[] | null): boolean {
  return (ps ?? []).some((p) => isPair(p[0], p[1]) && isHeldout(pairIds(p)));
}

const END_TEXT: Record<RunEnd, string> = {
  done: LANG.endDone, none: LANG.endNone, malformed: LANG.endMalformed,
  timeout: LANG.endTimeout, replaced: LANG.endReplaced,
  moved: LANG.endMoved,
};

function Request({ words }: { words: string[] }) {
  return (
    <p className={styles.msgUser}>
      <span className={styles.srOnly}>{LANG.you}: </span>{words.join(" ")}
    </p>);
}

function Reasoning({ trace }: { trace: string[] | null }) {
  return (
    <p>
      <span className={styles.langKey}>{LANG.reasoning}</span>{" "}
      {trace ? <span className={`${styles.mono} ${styles.trace}`}>
        {trace.join(" ")}</span>
        : <span className={styles.small}>{LANG.thinking}</span>}
    </p>);
}

/** A run's live status: the pair, the done checks, the end, the verdict.
 * `understood` (instructions only) adds the mismatch notice. */
function Run({ r, understood }: {
  r: RunStatus;
  understood: { grounded: Pair[] | null; meant: Pair[] | null } | null;
}) {
  const t = r.truth;
  const g = understood?.grounded ?? null, meant = understood?.meant ?? null;
  return (
    <>
      {r.current && r.end === null && (
        <p>{LANG.working(pairText(r.current[0], r.current[1]))}</p>)}
      {r.checks.length > 0 && (
        <div className={styles.checks}>
          <span className={styles.langKey}>{LANG.doneChecks}</span>
          <ol className={styles.checkList} title={LANG.doneCheckHint}>
            {r.checks.map((c, i) => (
              <li key={i} className={`${styles.check1} ${c.yes
                ? styles.checkYes : styles.checkNo} ${c.counted
                ? styles.checkCounted : ""}`}
                aria-label={c.yes ? LANG.doneCheckYes : LANG.doneCheckNo}
              />))}
          </ol>
        </div>)}
      {r.end && <p className={styles.langEnd}>{END_TEXT[r.end]}</p>}
      {r.cut && <p className={styles.small}>{LANG.truthCut}</p>}
      {t && (
        <div className={styles.truth}>
          <span className={styles.langKey}>{LANG.truthTitle}</span>
          {t.delivered !== null ? (
            <p className={t.delivered ? styles.truthYes : styles.truthNo}>
              <b>{LANG.truthDelivered(t.delivered)}</b></p>
          ) : t.against === null ? <p>{LANG.truthNoCheck}</p> : null}
          {t.heldDuringRun && <p>{LANG.truthTimeoutDone}</p>}
          {t.against && (
            <p className={styles.small}>{t.fromWords
              ? LANG.truthAgainst(fmtPairs(t.against))
              : LANG.truthAgainstGrounded}</p>)}
          {meant && g && !samePairs(meant, g) && (
            <p className={styles.notice}>
              {LANG.truthMismatch(fmtPairs(meant), fmtPairs(g))}</p>)}
          <p className={styles.small}>{LANG.truthHint}</p>
        </div>)}
    </>);
}

function EntryView({ e }: { e: Entry }) {
  if (e.kind === "moved") {
    return (
      <li className={styles.turn} data-kind={e.kind}
        data-end={e.run ? e.run.end ?? "" : undefined}>
        <p className={styles.event}>{LANG.moved(e.obj, e.shape)}
          {e.run && <> {LANG.movedRestart}</>}</p>
        {e.run && (
          <div className={styles.msgModel}>
            <Run r={e.run} understood={null} />
          </div>)}
      </li>);
  }
  return (
    <li className={styles.turn} data-kind={e.kind}
      data-end={e.kind === "instruction" ? e.run.end ?? "" : undefined}>
      <Request words={e.words} />
      <div className={styles.msgModel}>
        <span className={styles.srOnly}>{LANG.model}:</span>
        {e.kind === "notice" && (
          <p className={styles.notice}>{e.notice}</p>)}
        {e.kind === "question" && (
          <>
            <Reasoning trace={e.trace} />
            {e.answer && (
              <>
                <p>
                  <span className={styles.langKey}>{LANG.answer}</span>{" "}
                  <b>{e.answer.join(" ")}</b>
                </p>
                <p className={styles.small}>{LANG.questionNoRun}</p>
              </>)}
          </>)}
        {e.kind === "instruction" && (
          <>
            <Reasoning trace={e.trace} />
            {(e.trace !== null || e.run.end !== null) && (
              <p>
                <span className={styles.langKey}>{LANG.understood}</span>{" "}
                {e.grounded ? <b>{fmtPairs(e.grounded)}</b>
                  : LANG.understoodNone}
                {heldoutIn(e.grounded) && (
                  <>{" "}<span className={styles.heldout}
                    title={LANG.heldoutHint}>{LANG.heldout}</span></>)}
              </p>)}
            <Run r={e.run} understood={e} />
          </>)}
      </div>
    </li>);
}

export default function Chat({
  entries, queued, chips, text, onText, onSend,
}: {
  entries: Entry[];
  /** messages not sent yet, in order */
  queued: string[];
  chips: Chip[];
  text: string;
  onText: (t: string) => void;
  onSend: (t: string) => void;
}) {
  const logRef = useRef<HTMLOListElement>(null);
  const scrolledUpRef = useRef(false);

  // keep the newest entry in view unless the reader scrolled up; no
  // dependency array: a run updates its entry every step
  useEffect(() => {
    const el = logRef.current;
    if (el && !scrolledUpRef.current) el.scrollTop = el.scrollHeight;
  });

  const onScroll = () => {
    const el = logRef.current;
    if (!el) return;
    scrolledUpRef.current = el.scrollHeight - el.scrollTop
      - el.clientHeight > 32;
  };

  return (
    <section className={styles.chat} aria-labelledby="lang-h">
      <h2 id="lang-h" className={styles.h2}>{LANG.panelTitle}</h2>
      <ol ref={logRef} className={styles.log} role="log" aria-live="polite"
        aria-label={LANG.logLabel} onScroll={onScroll} tabIndex={0}>
        {entries.length === 0 && queued.length === 0 && (
          <li className={styles.empty}>{LANG.waiting}</li>)}
        {entries.map((e) => <EntryView key={e.id} e={e} />)}
        {queued.map((q, i) => (
          <li key={`q${i}`} className={styles.turn}>
            <p className={`${styles.msgUser} ${styles.msgQueued}`}>
              <span className={styles.srOnly}>{LANG.you}: </span>{q}</p>
            <p className={`${styles.small} ${styles.queuedNote}`}>
              {LANG.queued}</p>
          </li>))}
      </ol>
      {chips.length > 0 && (
        <div className={styles.chipsWrap}>
          <span className={styles.small} id="chips-h">{LANG.chipsLabel}</span>
          <ul className={styles.chips} aria-labelledby="chips-h">
            {chips.map((c) => (
              <li key={c.text}>
                <button type="button" className={styles.chip}
                  onClick={() => onSend(c.text)}>
                  <span className={styles.chipKind}>
                    {LANG.chipKinds[c.kind]}</span>{c.text}
                </button>
              </li>))}
          </ul>
        </div>)}
      <form className={styles.ask}
        onSubmit={(e) => { e.preventDefault(); onSend(text); }}>
        <label htmlFor="say">{LANG.boxLabel}</label>
        <div className={styles.askRow}>
          <input id="say" className={styles.input} value={text}
            placeholder={LANG.boxPlaceholder} spellCheck={false}
            autoComplete="off" autoCapitalize="none"
            onChange={(e) => onText(e.target.value)} />
          <button type="submit" className={`${styles.btn} ${styles.btnPrimary}`}>
            {LANG.run}</button>
        </div>
      </form>
    </section>
  );
}
