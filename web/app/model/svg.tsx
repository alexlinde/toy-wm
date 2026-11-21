import styles from "./model.module.css";

/** Shared drawing pieces for the two diagrams: boxes with centred text
 * lines and arrows, all coloured by the site's CSS variables. */

export type BoxKind = "plain" | "model" | "tokens" | "training" | "optional";

export function Box({ x, y, w, h, lines, kind = "plain" }: {
  x: number; y: number; w: number; h: number; lines: string[];
  kind?: BoxKind;
}) {
  const top = y + h / 2 - ((lines.length - 1) * 17) / 2 + 5;
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={8}
        className={`${styles.box} ${styles[kind]}`} />
      {lines.map((t, i) => (
        <text key={t} x={x + w / 2} y={top + i * 17} textAnchor="middle"
          className={i === 0 && (kind === "model" || kind === "optional") ? styles.boxTitle
            : styles.svgText}>{t}</text>))}
    </g>
  );
}

export function Label({ x, y, lines, anchor = "middle" }: {
  x: number; y: number; lines: string[];
  anchor?: "start" | "middle" | "end";
}) {
  return (
    <>
      {lines.map((t, i) => (
        <text key={t} x={x} y={y + i * 16} textAnchor={anchor}
          className={styles.svgNote}>{t}</text>))}
    </>
  );
}

/** A polyline with an arrow head at its end. */
export function Arrow({ d, head, dashed = false }: {
  d: string; head: string; dashed?: boolean;
}) {
  return (
    <path d={d} fill="none" markerEnd={`url(#${head})`}
      className={dashed ? styles.arrowDashed : styles.arrow} />
  );
}

export function Defs({ id }: { id: string }) {
  return (
    <defs>
      <marker id={id} viewBox="0 0 10 10" refX={9} refY={5}
        markerWidth={8} markerHeight={8} orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" className={styles.arrowHead} />
      </marker>
    </defs>
  );
}
