import { Manifest, RLDecision } from "../../lib/policy";
import {
  DETAILS, TF2_LAB_WINS, armCopy, taskCopy,
} from "../content";
import { PanelState } from "./ScenePanel";
import styles from "./viewer.module.css";

function decisionLine(d: RLDecision | null, nDraws: number | undefined) {
  if (!d) return DETAILS.readoutWaiting;
  return `replan #${d.replan}: picked ${d.fromEdit
      ? "an EDITED draw" : "an unedited base draw"} `
    + `(#${d.fromEdit ? d.idx - (nDraws ?? 0) : d.idx} of ${nDraws}) `
    + `· Q=${d.q.toFixed(3)} · best base ${d.bestBaseQ.toFixed(3)}`
    + ` · best edited ${d.bestEditQ.toFixed(3)} · heads `
    + `${d.pair[0]},${d.pair[1]} · ${d.ms.toFixed(0)} ms`;
}

/** Everything lab-facing, collapsed by default. */
export default function Details({ task, manifest, taskArms, panels }: {
  task: string;
  manifest: Manifest | null;
  taskArms: string[];
  panels: PanelState[];
}) {
  const tc = taskCopy(task);
  return (
    <details className={styles.disclosure}>
      <summary>{DETAILS.heading}</summary>
      <div className={styles.disclosureBody}>
        <p>{DETAILS.contract}</p>
        <p><b>{DETAILS.r6Title}</b> {DETAILS.r6}</p>
        <p>{DETAILS.compute}</p>
        {task === "tf2_stack" && (
          <p>{DETAILS.tf2(TF2_LAB_WINS[0], TF2_LAB_WINS.slice(1).join(", "))}</p>
        )}
        <p><b>{DETAILS.goalLab}:</b> {tc.goalLab}.{" "}
          <span className={styles.mono}>{tc.distLabel}</span></p>
        {manifest && (
          <>
            <h3 className={styles.h3}>{DETAILS.armsHeading}</h3>
            <ul className={styles.detailList}>
              {taskArms.map((a) => {
                const info = manifest.models[a];
                const isRL = info?.kind === "rl";
                return (
                  <li key={a}>
                    <p><b>{armCopy(a).label}</b>{" "}
                      <span className={styles.mono}>({a})</span>
                      {armCopy(a).blurb ? <>: {armCopy(a).blurb}</> : null}
                      {info ? <> · {DETAILS.heldout} {info.heldout}</>
                        : null}</p>
                    <p className={`${styles.mono} ${styles.small}`}>
                      {a}: {isRL
                        ? `${info?.run}/${info?.ckpt} (${info?.step} env steps; base ${info?.base_run}/${info?.base_ckpt}; N=${info?.n_draws}, β=${info?.beta}, ${info?.n_heads} heads)`
                        : info?.ckpt} @ {manifest.code_git_sha?.slice(0, 8)}
                      {" — "}{tc.goalLab}.
                    </p>
                  </li>
                );
              })}
            </ul>
            <p>{DETAILS.sameScene}</p>
          </>
        )}
        <h3 className={styles.h3}>{DETAILS.liveReadout}</h3>
        {panels.map((p, i) => {
          const info = manifest?.models[p.arm];
          return (
            <p key={i} className={`${styles.mono} ${styles.small}`}>
              [{p.arm}] t={p.t} {tc.distLabel}=
              {p.dist === null ? "–" : p.dist.toFixed(1)}u{" "}
              {p.ms.toFixed(0)}ms/step
              {info?.kind === "rl"
                ? <><br />{decisionLine(p.decision, info.n_draws)}</> : null}
            </p>
          );
        })}
      </div>
    </details>
  );
}
