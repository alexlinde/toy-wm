"use client";

import { ReactNode, useEffect, useRef } from "react";
import { Pair, isPair, pairIds } from "../../lib/lang";
import { Chip } from "../../lib/phrases";
import { OBS_PX } from "../../lib/raster";
import { isHeldout } from "../../lib/scenes4";
import { Call, Entry, RunEnd, RunStatus } from "../chat";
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

/** The observation a call was given, drawn small with crisp pixels. */
function Frame({ obs, label }: { obs: Uint8Array; label: string }) {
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
    className={styles.thumb} role="img" aria-label={label} />;
}

/** One language-model call: why it was made, its input and its output,
 * exactly as sent and produced. `live`: false keeps screen readers from
 * announcing its updates (the latest done check is replaced in place). */
function CallBlock({ c, live, children }: {
  c: Call;
  live: boolean;
  children?: ReactNode;
}) {
  const title = c.kind === "done" ? LANG.callDone(c.t)
    : LANG.callTitles[c.kind];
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
          <p className={c.kind === "done" ? styles.callOutDone : undefined}>
            <span className={styles.ioKey}>{LANG.output}</span>{" "}
            {c.trace === null || c.answer === null
              ? <span className={styles.small}>{LANG.thinking}</span>
              : <>
                  <span className={`${styles.mono} ${styles.trace}`}>
                    {c.trace.join(" ")}</span>{" "}
                  <b className={styles.mono}>{c.answer.join(" ")}</b>
                </>}
          </p>
          {children}
        </div>
      </div>
    </div>);
}

/** A run: its calls (grounding, what-now, the latest done check), its
 * progress, its end and the lab verdict. `meant` (instructions only)
 * adds the mismatch notice under the grounding call. */
function Run({ r, meant }: { r: RunStatus; meant: Pair[] | null }) {
  const t = r.truth;
  const g = r.grounding, gp = r.grounded;
  const groundingDone = g !== null && g.answer !== null;
  return (
    <>
      {g && (
        <CallBlock c={g} live>
          {heldoutIn(gp) && (
            <p><span className={styles.heldout} title={LANG.heldoutHint}>
              {LANG.heldout}</span></p>)}
          {meant && gp && !samePairs(meant, gp) && (
            <p className={styles.notice}>
              {LANG.truthMismatch(fmtPairs(meant), fmtPairs(gp))}</p>)}
        </CallBlock>)}
      {groundingDone && gp === null && <p>{LANG.understoodNone}</p>}
      {r.whatnows.map((c, i) => <CallBlock key={i} c={c} live />)}
      {r.current && r.end === null && (
        <p>{LANG.working(pairText(r.current[0], r.current[1]))}</p>)}
      {r.latest && <CallBlock c={r.latest} live={false} />}
      {r.end && <p className={styles.langEnd}>{END_TEXT[r.end]}</p>}
      {r.cut && <p className={styles.small}>{LANG.truthCut}</p>}
      {t && (
        <div className={styles.truth}>
          <span className={styles.langKey}>{LANG.truthTitle}</span>
          {t.delivered !== null ? (
            <p className={t.delivered ? styles.truthYes : styles.truthNo}>
              <b>{LANG.truthDelivered(t.delivered)}</b></p>
          ) : !t.checkable ? <p>{LANG.truthNoCheck}</p> : null}
          {t.heldDuringRun && <p>{LANG.truthTimeoutDone}</p>}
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
            {e.run.grounding === null && e.run.end === null && (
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
