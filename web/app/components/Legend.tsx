import {
  COLOR_BG, COLOR_EFFECTOR, COLOR_EFFECTOR_GRIP, COLOR_GROUND, OBJECT_COLORS,
} from "../../lib/raster";
import { TILE_COLOR_A, TILE_COLOR_B } from "../../lib/scenes";
import { LEGEND, taskCopy } from "../content";
import styles from "./viewer.module.css";

const rgb = (c: readonly number[]) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
const edge = "rgba(128,128,128,0.6)";

/** Swatches use the exact colours drawn by lib/raster.ts; every swatch has
 * a text description (nothing is conveyed by colour alone). */
export default function Legend({ task }: { task: string }) {
  const t = taskCopy(task);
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
            <circle cx="7" cy="12" r="4.5" fill={rgb(OBJECT_COLORS[0])} />
            <rect x="13" y="7.5" width="9" height="9"
              fill={rgb(OBJECT_COLORS[2])} />
          </>)}
          <span>{I.objects}</span>
        </li>
        <li>
          {sw(t.hasMarker ? <>
            <circle cx="7" cy="12" r="5" fill="none" strokeWidth="1.8"
              stroke={rgb(OBJECT_COLORS[1])} />
            <rect x="13" y="7" width="9" height="9" fill="none"
              strokeWidth="1.8" stroke={rgb(OBJECT_COLORS[2])} />
          </> : <path d="M5 5l14 14M19 5L5 19" stroke={edge}
                      strokeWidth="1.5" />)}
          <span>{t.hasMarker ? I.marker : I.markerNone}</span>
        </li>
        {t.hasPedestal && (
          <li>
            {sw(<rect x="6" y="12" width="12" height="9"
                 fill={rgb(COLOR_GROUND)} />)}
            <span>{I.pedestal}</span>
          </li>
        )}
        {t.hasTiles && (
          <li>
            {sw(<>
              <rect x="1" y="17" width="10" height="7"
                fill={rgb(TILE_COLOR_A)} />
              <rect x="13" y="17" width="10" height="7"
                fill={rgb(TILE_COLOR_B)} />
            </>)}
            <span>{I.tiles}</span>
          </li>
        )}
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
