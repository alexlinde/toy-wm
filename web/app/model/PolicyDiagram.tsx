import { POLICY, POLICY_DIAGRAM as D } from "./content";
import styles from "./model.module.css";
import { Arrow, Box, Defs, Label } from "./svg";

/** Figure 2: the policy network, top to bottom. */
export default function PolicyDiagram() {
  return (
    <figure className={styles.figure}>
      <div className={styles.scroll}>
        <svg viewBox="0 0 700 510" role="img" aria-label={POLICY.alt}
          className={styles.svg} style={{ minWidth: 620 }}>
          <title>{POLICY.alt}</title>
          <Defs id="head-policy" />
          <Box x={180} y={10} w={240} h={46} lines={D.frames} />
          <Box x={180} y={88} w={240} h={46} lines={D.cnn} kind="model" />
          <Box x={180} y={166} w={240} h={46} lines={D.keypoints} />
          <Box x={5} y={166} w={140} h={46} lines={D.gripper} />
          <Box x={180} y={250} w={240} h={40} lines={D.summary} kind="model" />
          <Box x={180} y={344} w={240} h={46} lines={D.denoiser} kind="model" />
          <Box x={180} y={440} w={240} h={46} lines={D.actions} />
          <Box x={450} y={80} w={150} h={54} lines={D.tokens} kind="tokens" />
          <Box x={5} y={250} w={150} h={56} lines={D.head} kind="training" />

          <Arrow head="head-policy" d="M 300 56 L 300 88" />
          <Arrow head="head-policy" d="M 300 134 L 300 166" />
          <Arrow head="head-policy" d="M 300 212 L 300 250" />
          <Arrow head="head-policy" d="M 145 195 L 160 195 L 160 262 L 180 262" />
          <Arrow head="head-policy" d="M 300 290 L 300 344" />
          <Arrow head="head-policy" d="M 300 390 L 300 440" />

          <Arrow head="head-policy" d="M 450 111 L 420 111" />
          <Arrow head="head-policy" d="M 480 134 L 480 367 L 420 367" />
          <Label x={492} y={170} lines={D.film} anchor="start" />
          <Label x={492} y={350} lines={D.concat} anchor="start" />

          <Arrow head="head-policy" dashed d="M 180 278 L 155 278" />
          <Label x={80} y={326} lines={[D.trainingOnly]} />
        </svg>
      </div>
      <figcaption>{POLICY.figCaption}</figcaption>
    </figure>
  );
}
