"use client";

import { ReactNode, useEffect, useRef } from "react";
import { CANNOT, Pair, questionForm, refusalOf } from "../../lib/lang";
import { Chip } from "../../lib/phrases";
import { OBS_PX } from "../../lib/raster";
import {
  Call, DemoEnd, Entry, RunEnd, RunStatus, Verdict, demoVerdict, verdictOf,
} from "../chat";
import { LANG, pairText } from "../content";
import styles from "./viewer.module.css";

/** The conversation with the language layer (layout after toy-cot's
 * ChatLog): a scrolling transcript, then the example chips and the text
 * box. Each turn shows the request as the model read it and every
 * language-model call made for it, literally: input (the frame and the
 * prompt tokens) and output (the reasoning trace and the answer tokens).
 * The page adds only the run's progress, its end and the lab verdict.
 * Presentational only: the Viewer owns the turns. */

const fmtPairs = (ps: Pair[]) =>
  ps.map(([o, d]) => pairText(o, d)).join(", then ");

const samePairs = (a: Pair[], b: Pair[]) => a.length === b.length
  && a.every((p, i) => p[0] === b[i][0] && p[1] === b[i][1]);

const END_TEXT: Record<RunEnd, string> = {
  done: LANG.endDone, none: LANG.endNone, cannot: LANG.endCannot,
  malformed: LANG.endMalformed,
  timeout: LANG.endTimeout, replaced: LANG.endReplaced,
  moved: LANG.endMoved, tookOver: LANG.endTookOver,
};

/** The verdict word after an end line. */
function VerdictWord({ v }: { v: Verdict }) {
  return (
    <span title={LANG.verdictHint}
      className={v === "verified" ? styles.truthYes
        : v === "pending" ? undefined : styles.truthNo}>
      {LANG.verdict[v]}</span>);
}

function Request({ words }: { words: string[] }) {
  return (
    <p className={styles.msgUser}>
      <span className={styles.srOnly}>{LANG.you}: </span>{words.join(" ")}
    </p>);
}

/** The observation a call was given, drawn small with crisp pixels. */
function Frame({ obs, label, small }: {
  obs: Uint8Array;
  label: string;
  small?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(OBS_PX, OBS_PX);
    for (let k = 0; k < OBS_PX * OBS_PX; k++) {
      img.data[k * 4] = obs[k * 3];
      img.data[k * 4 + 1] = obs[k * 3 + 1];
      img.data[k * 4 + 2] = obs[k * 3 + 2];
      img.data[k * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [obs]);
  return <canvas ref={ref} width={OBS_PX} height={OBS_PX}
    className={small ? styles.thumbSmall : styles.thumb} role="img"
    aria-label={label} />;
}

/** A call that answered `cannot` (a stack that is not allowed): the
 * reason step the model wrote last in its working, quoted, and a plain
 * line on the rule it refers to. */
function CannotReason({ trace }: { trace: string[] }) {
  const r = refusalOf(trace);
  if (r === null) return <p>{LANG.cannotNoReason}</p>;
  const said = r.step.slice(0, -1).join(" ");
  return <p className={styles.refusal}>{LANG.cannotSaid(said)}{" "}
    {LANG.cannotWhy[r.reason]}</p>;
}

const isCannot = (c: Call) => c.answer !== null && c.trace !== null
  && c.answer.length === 1 && c.answer[0] === CANNOT;

/** One language-model call (grounding, what-now or a question): why it
 * was made, its input and its output, exactly as sent and produced.
 * `live`: false keeps screen readers from announcing its updates. */
function CallBlock({ c, live, children }: {
  c: Call;
  live: boolean;
  children?: ReactNode;
}) {
  const title = c.kind === "question" && questionForm(c.prompt) === "done"
    ? LANG.callTitles.questionDone
    : LANG.callTitles[c.kind as keyof typeof LANG.callTitles];
  return (
    <div className={styles.call} aria-live={live ? undefined : "off"}>
      <p className={styles.callTitle}>{title}</p>
      <div className={styles.callBody}>
        <Frame obs={c.frame} label={LANG.frameAlt} />
        <div className={styles.callIO}>
          <p>
            <span className={styles.ioKey}>{LANG.input}</span>{" "}
            <span className={styles.mono}>{c.prompt.join(" ")}</span>
          </p>
          <p>
            <span className={styles.ioKey}>{LANG.output}</span>{" "}
            {c.trace === null || c.answer === null
              ? <span className={styles.small}>{LANG.thinking}</span>
              : <>
                  <span className={`${styles.mono} ${styles.trace}`}>
                    {c.trace.join(" ")}</span>{" "}
                  <b className={styles.mono}>{c.answer.join(" ")}</b>
                </>}
          </p>
          {c.kind !== "question" && isCannot(c)
            && <CannotReason trace={c.trace as string[]} />}
          {children}
        </div>
      </div>
    </div>);
}

/** A stretch of consecutive done checks: one tight row each (frame,
 * step, the question as sent, any trace, the answer), under one label.
 * Not announced row by row (aria-live off). */
function Checks({ cs }: { cs: Call[] }) {
  return (
    <div className={styles.checks} aria-live="off">
      <p className={styles.callTitle}>{LANG.callDone}</p>
      <ol className={styles.checkList}>
        {cs.map((c, i) => (
          <li key={i} className={styles.checkRow}>
            <Frame obs={c.frame} label={LANG.frameAlt} small />
            <span className={`${styles.small} ${styles.mono}`}>
              {LANG.checkStep(c.t)}</span>
            <span className={styles.mono}>{c.prompt.join(" ")}</span>
            {c.trace !== null && c.trace.length > 0 && (
              <span className={`${styles.mono} ${styles.trace}`}>
                {c.trace.join(" ")}</span>)}
            {c.answer === null
              ? <span className={styles.small}>{LANG.thinking}</span>
              : <b className={styles.mono}>{c.answer.join(" ")}</b>}
          </li>))}
      </ol>
    </div>);
}

/** A run: every language-model call in the order it was made (the call
 * in progress last), consecutive done checks as one compact list; then
 * its progress and its end with the verdict on one line. `meant` (instructions only)
 * adds the mismatch notice under the grounding call. */
function Run({ r, meant }: { r: RunStatus; meant: Pair[] | null }) {
  const v = verdictOf(r);
  const gp = r.grounded;
  const groups: (Call | Call[])[] = [];
  for (const c of r.calls) {
    const last = groups[groups.length - 1];
    if (c.kind === "done" && Array.isArray(last)) last.push(c);
    else groups.push(c.kind === "done" ? [c] : c);
  }
  return (
    <>
      {groups.map((x, i) => Array.isArray(x)
        ? <Checks key={i} cs={x} />
        : x.kind === "grounding" ? (
          <div key={i} className={styles.call}>
            <CallBlock c={x} live>
              {meant && gp && !samePairs(meant, gp) && (
                <p className={styles.notice}>
                  {LANG.truthMismatch(fmtPairs(meant), fmtPairs(gp))}</p>)}
            </CallBlock>
            {x.answer !== null && gp === null && !isCannot(x)
              && <p>{LANG.understoodNone}</p>}
          </div>)
        : <CallBlock key={i} c={x} live />)}
      {r.current && r.end === null && (
        <p>{LANG.working(pairText(r.current[0], r.current[1]))}</p>)}
      {r.end && (
        <p className={styles.langEnd}>{END_TEXT[r.end]}
          {v && <> – <VerdictWord v={v} /></>}</p>)}
    </>);
}

/** A demonstration's end: its steps and the lab rule on one line, then
 * where it was kept; or that it was discarded. */
function DemoEndLines({ end }: { end: DemoEnd }) {
  if (end.kind === "discarded") {
    return <p className={styles.langEnd}>{LANG.demoDiscarded}</p>;
  }
  return (
    <>
      <p className={styles.langEnd}>{LANG.demoEnd(end.steps)} –{" "}
        <VerdictWord v={demoVerdict(end.verified)} /></p>
      <p>{end.persisted ? LANG.demoSaved(end.count)
        : LANG.demoSavedVisit(end.count)}</p>
    </>);
}

function EntryView({ e }: { e: Entry }) {
  if (e.kind === "demo") {
    return (
      <li className={styles.turn} data-kind={e.kind}
        data-end={e.end ? e.end.kind : ""}>
        <p className={styles.event}>
          {LANG.tookOver(pairText(e.pair[0], e.pair[1]))}</p>
        {e.end && (
          <div className={styles.msgModel}><DemoEndLines end={e.end} /></div>)}
      </li>);
  }
  if (e.kind === "moved") {
    return (
      <li className={styles.turn} data-kind={e.kind}
        data-end={e.run ? e.run.end ?? "" : undefined}>
        <p className={styles.event}>{LANG.moved(e.obj, e.shape)}
          {e.run && <> {LANG.movedRestart}</>}</p>
        {e.run && (
          <div className={styles.msgModel}>
            <Run r={e.run} meant={null} />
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
        {e.kind === "question" && <CallBlock c={e.call} live />}
        {e.kind === "instruction" && (
          <>
            {e.run.calls.length === 0 && e.run.end === null && (
              <p className={styles.small}>{LANG.thinking}</p>)}
            <Run r={e.run} meant={e.meant} />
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
    <section className={styles.chat} aria-label={LANG.panelTitle}>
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
