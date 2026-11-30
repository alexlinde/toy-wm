import { Table as TableData } from "./content";
import styles from "./model.module.css";
import Rich from "./Rich";

/** A captioned data table; the first column holds the row headers. */
export default function DataTable({ t }: { t: TableData }) {
  const cls = (c: number) => (t.numeric.includes(c) ? styles.num : undefined);
  const last = t.rows.length - 1;
  return (
    <div className={styles.tableWrap} tabIndex={0} role="region"
      aria-label={t.caption}>
      <table className={t.fit ? `${styles.table} ${styles.fit}` : styles.table}>
        <caption>{t.caption}</caption>
        <thead>
          <tr>{t.head.map((h, c) => (
            <th key={c} scope="col" className={cls(c)}>{h}</th>))}</tr>
        </thead>
        <tbody>
          {t.rows.map((r, i) => (
            <tr key={r[0]}
              className={t.total && i === last ? styles.total : undefined}>
              <th scope="row"><Rich text={r[0]} /></th>
              {r.slice(1).map((v, c) => (
                <td key={c} className={cls(c + 1)}>{v}</td>))}
            </tr>))}
        </tbody>
      </table>
    </div>
  );
}
