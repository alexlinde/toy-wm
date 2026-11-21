import { SYSTEM, SYSTEM_DIAGRAM as D } from "./content";
import styles from "./model.module.css";
import { Arrow, Box, Defs, Label } from "./svg";

/** Figure 1: the language layer, the policy and the world. */
export default function SystemDiagram() {
  return (
    <figure className={styles.figure}>
      <div className={styles.scroll}>
        <svg viewBox="0 -150 900 510" role="img" aria-label={SYSTEM.alt}
          className={styles.svg} style={{ minWidth: 660 }}>
          <title>{SYSTEM.alt}</title>
          <Defs id="head-system" />
          <Box x={10} y={40} w={140} h={44} lines={D.words} />
          <Box x={10} y={130} w={140} h={50} lines={D.frame} />
          <Box x={230} y={60} w={170} h={110} lines={D.lang} kind="model" />
          <Box x={510} y={60} w={160} h={110} lines={D.policy} kind="model" />
          <Box x={780} y={60} w={110} h={110} lines={D.world} />
          <Box x={440} y={255} w={150} h={40} lines={D.lastFrames} />
          <Box x={610} y={255} w={160} h={44} lines={D.gripper} />

          <Box x={440} y={-135} w={300} h={96} lines={D.predictor} kind="optional" />
          <Label x={420} y={-100} lines={D.optional} anchor="end" />
          <Arrow head="head-system" dashed d="M 560 60 L 560 -39" />
          <Label x={572} y={0} lines={D.plans} anchor="start" />
          <Arrow head="head-system" dashed d="M 740 -87 L 835 -87 L 835 60" />
          <Label x={825} y={-10} lines={D.chosen} anchor="end" />

          <Arrow head="head-system" d="M 150 62 L 230 85" />
          <Arrow head="head-system" d="M 150 152 L 230 145" />
          <Arrow head="head-system" d="M 400 125 L 510 125" />
          <Label x={460} y={78} lines={D.tokens} />
          <Arrow head="head-system" d="M 670 115 L 780 115" />
          <Label x={725} y={100} lines={D.actions} />
          <Arrow head="head-system" d="M 515 255 L 560 170" />
          <Arrow head="head-system" d="M 690 255 L 640 170" />

          <Arrow head="head-system" dashed d="M 80 180 L 80 225 L 280 225 L 280 170" />
          <Label x={90} y={248} lines={D.doneCheck} anchor="start" />

          <Arrow head="head-system" d="M 835 170 L 835 335 L 350 335 L 350 170" />
          <Arrow head="head-system" d="M 515 335 L 515 295" />
          <Label x={600} y={326} lines={D.newFrame} />
        </svg>
      </div>
      <figcaption>{SYSTEM.figCaption}</figcaption>
    </figure>
  );
}
