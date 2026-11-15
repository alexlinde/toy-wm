import { LangManifest } from "../../lib/lang";
import { Manifest } from "../../lib/policy";
import { DETAILS, LANG, TASK } from "../content";
import { PanelState } from "./ScenePanel";
import styles from "./viewer.module.css";

/** Everything lab-facing, collapsed by default. */
export default function Details({ manifest, langManifest, panel, s2ms }: {
  manifest: Manifest | null;
  langManifest: LangManifest | null;
  panel: PanelState;
  /** wall-clock ms of the last language-model call */
  s2ms: number;
}) {
  return (
    <details className={styles.disclosure}>
      <summary>{DETAILS.heading}</summary>
      <div className={styles.disclosureBody}>
        <p><b>{DETAILS.resultsTitle}</b> {DETAILS.results}</p>
        <p><b>{DETAILS.heldoutTitle}</b> {DETAILS.heldoutResults}</p>
        <p><b>{DETAILS.robustTitle}</b> {DETAILS.robust}</p>
        <p><b>{DETAILS.langTitle}</b> {DETAILS.lang}</p>
        <p><b>{DETAILS.langResultsTitle}</b> {DETAILS.langResults}</p>
        <p><b>{DETAILS.systemTitle}</b> {DETAILS.system}</p>
        <p>{DETAILS.langHonest}</p>
        <p><b>{DETAILS.routingTitle}</b> {LANG.routingNote}</p>
        <p><b>{DETAILS.seedTitle}</b> {DETAILS.seed} {DETAILS.langModel}</p>
        <p>{DETAILS.tokens}</p>
        <p>{DETAILS.contract}</p>
        <p>{DETAILS.compute}</p>
        <p>{DETAILS.langCompute}</p>
        <p>{DETAILS.interactive}</p>
        <p><b>{DETAILS.goalLab}:</b> {TASK.goalLab}.</p>
        {manifest && (
          <p className={`${styles.mono} ${styles.small}`}>
            {DETAILS.provenance}: {manifest.arm} · {manifest.ckpt.path}
            {" "}(step {manifest.ckpt.step}, {manifest.ckpt.weights} weights,
            sha256 {manifest.ckpt.sha256.slice(0, 12)}) · instr{" "}
            {manifest.instr_mode} · DDIM-{manifest.sampler.steps}
          </p>
        )}
        {langManifest && (
          <p className={`${styles.mono} ${styles.small}`}>
            {DETAILS.langProvenance}: {langManifest.id} ·{" "}
            {langManifest.ckpt.path} (step {langManifest.ckpt.step}, sha256
            {" "}{langManifest.ckpt.sha256.slice(0, 12)}) · vocabulary{" "}
            {Object.keys(langManifest.vocab).length} tokens · trace ≤{" "}
            {langManifest.max_trace} · done counts after{" "}
            {langManifest.k_done} yes, every {langManifest.cadence} steps
          </p>
        )}
        <h3 className={styles.h3}>{DETAILS.liveReadout}</h3>
        <p className={`${styles.mono} ${styles.small}`}>
          t={panel.t}/{panel.tMax} dist=
          {panel.dist === null ? "–" : panel.dist.toFixed(2)}u{" "}
          {panel.ms.toFixed(0)}ms/step · {LANG.s2ms(s2ms)}
        </p>
      </div>
    </details>
  );
}
