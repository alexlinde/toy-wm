import { LangManifest } from "../../lib/lang";
import { Manifest } from "../../lib/policy";
import { WMManifest } from "../../lib/wm";
import { DETAILS, LAB, LANG } from "../content";
import { PanelState } from "./ScenePanel";
import styles from "./viewer.module.css";

/** The bottom of the page: which checkpoints are running and how they
 * are configured (no lab results: those are on /model), and the live
 * numbers of the current step. */
export default function Readout({ manifest, langManifest, wmManifest, panel,
                                  s2ms }: {
  manifest: Manifest | null;
  langManifest: LangManifest | null;
  /** the world model's manifest (null until its switch first loads it) */
  wmManifest: WMManifest | null;
  panel: PanelState;
  /** wall-clock ms of the last language-model call */
  s2ms: number;
}) {
  return (
    <footer className={`${styles.readout} ${styles.mono} ${styles.small}`}>
      {manifest && (
        <p>
          {DETAILS.provenance}: {manifest.arm} · {manifest.ckpt.path}
          {" "}(step {manifest.ckpt.step}, {manifest.ckpt.weights} weights,
          sha256 {manifest.ckpt.sha256.slice(0, 12)}) · instr{" "}
          {manifest.instr_mode} · DDIM-{manifest.sampler.steps}
        </p>
      )}
      {langManifest && (
        <p>
          {DETAILS.langProvenance}: {langManifest.id} ·{" "}
          {langManifest.ckpt.path} (step {langManifest.ckpt.step}, sha256
          {" "}{langManifest.ckpt.sha256.slice(0, 12)}) · vocabulary{" "}
          {Object.keys(langManifest.vocab).length} tokens · trace ≤{" "}
          {langManifest.max_trace} · done counts after{" "}
          {langManifest.k_done} yes, every {langManifest.cadence} steps
        </p>
      )}
      <p>
        {DETAILS.worldModelProvenance}: {wmManifest?.id ?? LAB.wmId}
        {" "}· {wmManifest ? (<>{wmManifest.ckpt.path} (step{" "}
          {wmManifest.ckpt.step}, sha256{" "}
          {wmManifest.ckpt.sha256.slice(0, 12)}) ·{" "}
          {DETAILS.worldModelConfig(wmManifest.chooser.k,
                                    wmManifest.chooser.horizon)}</>)
          : DETAILS.worldModelNotLoaded}
      </p>
      <p>
        {DETAILS.liveReadout}: t={panel.t}/{panel.tMax} dist=
        {panel.dist === null ? "–" : panel.dist.toFixed(2)}u{" "}
        {panel.ms.toFixed(0)}ms/step · {LANG.s2ms(s2ms)}
      </p>
    </footer>
  );
}
