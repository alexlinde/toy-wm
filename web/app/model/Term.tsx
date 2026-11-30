"use client";

import { useEffect, useRef } from "react";
import type { Entry } from "./glossary";
import styles from "./model.module.css";

const GAP = 6;      // px between the term and its card
const EDGE = 12;    // px the card keeps from the window's sides
const NARROW = 560; // px: below this the card is a sheet at the bottom (CSS)

/** A term in the text and its explanation, a native popover: the browser
 * opens it, closes it on Escape or a click elsewhere, and returns focus. The
 * script only places it by the term (without it the card is a bottom
 * sheet). */
export default function Term({ id, words, entry }: {
  id: string; words: string; entry: Entry;
}) {
  const button = useRef<HTMLButtonElement>(null);
  const card = useRef<HTMLSpanElement>(null);
  const cardId = `term-${id}`;

  useEffect(() => {
    const b = button.current;
    const c = card.current;
    if (!b || !c) return;
    const place = () => {
      if (window.innerWidth < NARROW) {
        c.style.left = c.style.top = "";
        return;
      }
      const t = b.getBoundingClientRect();
      const left = Math.max(EDGE, Math.min(
        t.left, window.innerWidth - c.offsetWidth - EDGE));
      const below = t.bottom + GAP;
      const top = below + c.offsetHeight + EDGE <= window.innerHeight
        ? below : Math.max(EDGE, t.top - GAP - c.offsetHeight);
      c.style.left = `${left}px`;
      c.style.top = `${top}px`;
    };
    const toggled = (e: Event) => {
      const open = (e as ToggleEvent).newState === "open";
      b.setAttribute("aria-expanded", String(open));
      const on = open ? window.addEventListener : window.removeEventListener;
      on("scroll", place, true);
      on("resize", place);
      if (open) place();
    };
    c.addEventListener("toggle", toggled);
    return () => {
      c.removeEventListener("toggle", toggled);
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, []);

  return (
    <>
      <button ref={button} type="button" className={styles.term}
        popoverTarget={cardId} aria-expanded="false" aria-haspopup="dialog">
        {words}
      </button>
      <span ref={card} id={cardId} popover="auto" role="dialog"
        aria-labelledby={`${cardId}-title`} className={styles.card}>
        <b id={`${cardId}-title`} className={styles.cardTitle}>{entry.title}</b>
        <span className={styles.cardText}>{entry.what}</span>
        <span className={styles.cardText}>
          <b>In this model.</b> {entry.here}
        </span>
        <span className={styles.cardEnd}>
          <a href={entry.link.href} target="_blank" rel="noreferrer">
            Read more: {entry.link.label}
          </a>
          <button type="button" className={styles.cardClose}
            popoverTarget={cardId} popoverTargetAction="hide">
            Close
          </button>
        </span>
      </span>
    </>
  );
}
