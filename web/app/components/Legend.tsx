import {
  COLOR_BG, COLOR_EFFECTOR, COLOR_EFFECTOR_GRIP, COLOR_GROUND, OBJECT_COLORS,
} from "../../lib/raster";
import { TILE_COLORS } from "../../lib/scenes";
import { LEGEND } from "../content";
import styles from "./viewer.module.css";

const rgb = (c: readonly number[]) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;

/** Swatches use the exact colours drawn by lib/raster.ts; every swatch has
 * a text description (nothing is conveyed by colour alone). */
export default function Legend() {
  const I = LEGEND.items;
  const sw = (children: React.ReactNode) => (
    <svg className={styles.swatch} viewBox="0 0 24 24" aria-hidden="true"
      focusable="false">
      <rect width="24" height="24" rx="3" fill={rgb(COLOR_BG)} />
      {children}
    </svg>
  );
  return (
    <section className={styles.legend} aria-labelledby="legend-h">
      <h2 id="legend-h" className={styles.h2}>{LEGEND.heading}</h2>
      <p className={styles.muted}>{LEGEND.sideView}</p>
      <ul className={styles.legendList}>
        <li>
          {sw(<>
            <circle cx="7" cy="12" r="4.5" fill={rgb(COLOR_EFFECTOR)} />
            <circle cx="17" cy="12" r="4.5" fill={rgb(COLOR_EFFECTOR_GRIP)} />
          </>)}
          <span>{I.gripper}</span>
        </li>
        <li>
          {sw(<>
            <circle cx="6" cy="7" r="4" fill={rgb(OBJECT_COLORS[0])} />
            <rect x="14" y="3" width="8" height="8"
              fill={rgb(OBJECT_COLORS[1])} />
            <circle cx="6" cy="17" r="4" fill={rgb(OBJECT_COLORS[2])} />
            <rect x="14" y="13" width="8" height="8"
              fill={rgb(OBJECT_COLORS[3])} />
          </>)}
          <span>{I.objects}</span>
        </li>
        <li>
          {sw(<rect x="6" y="12" width="12" height="9"
               fill={rgb(COLOR_GROUND)} />)}
          <span>{I.pedestal}</span>
        </li>
        <li>
          {sw(<>
            {TILE_COLORS.map((c, i) => (
              <rect key={i} x={i * 6} y="17" width="6" height="7"
                fill={rgb(c)} />))}
          </>)}
          <span>{I.tiles}</span>
        </li>
        <li>
          {sw(<>
            <rect x="0" y="19" width="24" height="5"
              fill={rgb(COLOR_GROUND)} />
            <rect x="0" y="0" width="3" height="24"
              fill={rgb(COLOR_GROUND)} />
          </>)}
          <span>{I.ground}</span>
        </li>
      </ul>
    </section>
  );
}
