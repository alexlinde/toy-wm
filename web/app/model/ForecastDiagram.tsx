import { FORECAST_DIAGRAM as D } from "./content";
import styles from "./model.module.css";
import { Arrow, Box, Defs, Label } from "./svg";

/** Figure: the predictor (the optional world model). */
export default function ForecastDiagram() {
  return (
    <figure className={styles.figure}>
      <div className={styles.scroll}>
        <svg viewBox="0 0 700 490" role="img" aria-label={D.alt}
          className={styles.svg} style={{ minWidth: 560 }}>
          <title>{D.alt}</title>
          <Defs id="head-forecast" />
          <Box x={60} y={10} w={200} h={46} lines={D.frames} />
          <Box x={290} y={10} w={160} h={46} lines={D.gripper} />
          <Box x={130} y={90} w={240} h={46} lines={D.encoder} kind="model" />
          <Box x={130} y={170} w={240} h={54} lines={D.tokens} kind="tokens" />
          <Box x={450} y={170} w={220} h={54} lines={D.readout} />
          <Box x={130} y={290} w={240} h={64} lines={D.dynamics} kind="model" />
          <Box x={450} y={299} w={220} h={46} lines={D.action} />
          <Box x={130} y={410} w={240} h={54} lines={D.forecast} />

          <Arrow head="head-forecast" d="M 160 56 L 190 90" />
          <Arrow head="head-forecast" d="M 370 56 L 310 90" />
          <Arrow head="head-forecast" d="M 250 136 L 250 170" />
          <Arrow head="head-forecast" d="M 370 197 L 450 197" />
          <Arrow head="head-forecast" d="M 250 224 L 250 290" />
          <Arrow head="head-forecast" d="M 450 322 L 370 322" />
          <Arrow head="head-forecast" d="M 250 354 L 250 410" />
          <Arrow head="head-forecast" dashed d="M 130 340 L 100 340 L 100 304 L 130 304" />
          <Label x={50} y={316} lines={D.repeat} />
        </svg>
      </div>
      <figcaption>{D.figCaption}</figcaption>
    </figure>
  );
}
