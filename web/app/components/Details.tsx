import { Manifest } from "../../lib/policy";
import { DETAILS, taskCopy } from "../content";
import { PanelState } from "./ScenePanel";
import styles from "./viewer.module.css";

/** Everything lab-facing, collapsed by default. */
export default function Details({ task, manifest, panel }: {
  task: string;
  manifest: Manifest | null;
  panel: PanelState;
}) {
  const tc = taskCopy(task);
  return (
    <details className={styles.disclosure}>
      <summary>{DETAILS.heading}</summary>
      <div className={styles.disclosureBody}>
        <p><b>{DETAILS.resultsTitle}</b> {DETAILS.results}</p>
        <p><b>{DETAILS.heldoutTitle}</b> {DETAILS.heldoutResults}</p>
        <p><b>{DETAILS.robustTitle}</b> {DETAILS.robust}</p>
        <p><b>{DETAILS.seedTitle}</b> {DETAILS.seed}</p>
        <p>{DETAILS.tokens}</p>
        <p>{DETAILS.contract}</p>
        <p>{DETAILS.compute}</p>
        <p>{DETAILS.interactive}</p>
        <p><b>{DETAILS.goalLab}:</b> {tc.goalLab}.</p>
        {manifest && (
          <p className={`${styles.mono} ${styles.small}`}>
            {DETAILS.provenance}: {manifest.arm} · {manifest.ckpt.path}
            {" "}(step {manifest.ckpt.step}, {manifest.ckpt.weights} weights,
            sha256 {manifest.ckpt.sha256.slice(0, 12)}) · instr{" "}
            {manifest.instr_mode} · DDIM-{manifest.sampler.steps}
          </p>
        )}
        <h3 className={styles.h3}>{DETAILS.liveReadout}</h3>
        <p className={`${styles.mono} ${styles.small}`}>
          t={panel.t}/{panel.tMax} dist=
          {panel.dists === null ? "–"
            : panel.dists.map((d) => d.toFixed(2)).join(", ")}u{" "}
          {panel.ms.toFixed(0)}ms/step
        </p>
      </div>
    </details>
  );
}
