import type { Metadata } from "next";
import Link from "next/link";
import {
  BROWSER, FORECAST, LANGUAGE, LIMITS, MEASURED, MEASURED_DETAIL, PAGE,
  PARAM_TABLE, POLICY, SECTIONS, SYSTEM, TRAINING, WORLD, resultsTable,
} from "./content";
import styles from "./model.module.css";
import Rich from "./Rich";
import ForecastDiagram from "./ForecastDiagram";
import PolicyDiagram from "./PolicyDiagram";
import DataTable from "./Table";
import SystemDiagram from "./SystemDiagram";

export const metadata: Metadata = {
  title: PAGE.title,
  description: PAGE.description,
};

const [S1, S2, S3, S4, S5, S6, S7, S8, S9] = SECTIONS;

function Paragraphs({ items }: { items: string[] }) {
  return <>{items.map((p) => <p key={p}><Rich text={p} /></p>)}</>;
}

function Heading({ s }: { s: { id: string; title: string } }) {
  return <h2 id={s.id} className={styles.h2}>{s.title}</h2>;
}

export default function ModelPage() {
  return (
    <main className={styles.page}>
      <Link href="/" className={styles.back}>{PAGE.back}</Link>
      <h1 className={styles.h1}>{PAGE.h1}</h1>
      <p className={styles.lede}>{PAGE.lede}</p>
      <nav className={styles.toc} aria-label={PAGE.toc}>
        <div className={styles.tocTitle}>{PAGE.toc}</div>
        <ol>
          {SECTIONS.map((s) => (
            <li key={s.id}><a href={`#${s.id}`}>{s.title}</a></li>))}
        </ol>
      </nav>

      <section className={styles.section} aria-labelledby={S1.id}>
        <Heading s={S1} />
        <SystemDiagram />
        <Paragraphs items={SYSTEM.paragraphs} />
      </section>

      <section className={styles.section} aria-labelledby={S2.id}>
        <Heading s={S2} />
        <Paragraphs items={WORLD.paragraphs} />
      </section>

      <section className={styles.section} aria-labelledby={S3.id}>
        <Heading s={S3} />
        <p><Rich text={POLICY.intro} /></p>
        <PolicyDiagram />
        {POLICY.subsections.map((s) => (
          <div key={s.title}>
            <h3 className={styles.h3}>{s.title}</h3>
            <p><Rich text={s.text} /></p>
          </div>))}
        <DataTable t={PARAM_TABLE} />
      </section>

      <section className={styles.section} aria-labelledby={S4.id}>
        <Heading s={S4} />
        <p><Rich text={TRAINING.intro} /></p>
        <DataTable t={TRAINING.stageTable} />
        <Paragraphs items={TRAINING.paragraphs} />
        <h3 className={styles.h3}>{TRAINING.optimisedTitle}</h3>
        <Paragraphs items={TRAINING.optimised} />
        <h3 className={styles.h3}>{TRAINING.evidenceTitle}</h3>
        <p><Rich text={TRAINING.evidenceIntro} /></p>
        <ul>{TRAINING.evidence.map((e) => <li key={e}><Rich text={e} /></li>)}</ul>
      </section>

      <section className={styles.section} aria-labelledby={S5.id}>
        <Heading s={S5} />
        <p><Rich text={LANGUAGE.intro} /></p>
        <p><Rich text={LANGUAGE.architecture} /></p>
        <DataTable t={LANGUAGE.taskTable} />
        <Paragraphs items={LANGUAGE.training} />
        <h3 className={styles.h3}>{LANGUAGE.stackingTitle}</h3>
        <Paragraphs items={LANGUAGE.stacking} />
      </section>

      <section className={styles.section} aria-labelledby={S6.id}>
        <Heading s={S6} />
        <p><Rich text={FORECAST.intro} /></p>
        <ForecastDiagram />
        {FORECAST.detail.map((d) => (
          <p key={d.lead}><b>{d.lead}</b> <Rich text={d.text} /></p>))}
        <DataTable t={FORECAST.table} />
        <p>{FORECAST.after}</p>
        <p><b>{FORECAST.browser.lead}</b> {FORECAST.browser.text}</p>
      </section>

      <section className={styles.section} aria-labelledby={S7.id}>
        <Heading s={S7} />
        <p><Rich text={MEASURED.intro} /></p>
        <DataTable t={resultsTable()} />
        <h3 className={styles.h3}>{PAGE.inDetail}</h3>
        {MEASURED_DETAIL.map((d) => (
          <p key={d.lead}><b>{d.lead}</b> {d.text}</p>))}
      </section>

      <section className={styles.section} aria-labelledby={S8.id}>
        <Heading s={S8} />
        <p><Rich text={BROWSER.intro} /></p>
        {BROWSER.paragraphs.map((d) => (
          <p key={d.text}>{d.lead && <b>{d.lead} </b>}{d.text}</p>))}
      </section>

      <section className={styles.section} aria-labelledby={S9.id}>
        <Heading s={S9} />
        <ul>{LIMITS.map((l) => <li key={l}>{l}</li>)}</ul>
      </section>
    </main>
  );
}
