"use client";

import { ReactNode } from "react";
import styles from "./viewer.module.css";

export interface SegOption {
  value: string;
  label: ReactNode;
  sub?: string;
}

/** Radio-group segmented control (native radios: arrow keys, focus ring,
 * labelled by the group legend). */
export default function Segmented({ legend, name, value, options, onChange,
                                    cards, hideLegend, disabled }: {
  legend: string;
  name: string;
  value: string;
  options: SegOption[];
  onChange: (v: string) => void;
  cards?: boolean;
  hideLegend?: boolean;
  disabled?: boolean;
}) {
  return (
    <fieldset className={styles.segGroup} disabled={disabled}>
      <legend className={hideLegend ? styles.srOnly : styles.segLegend}>
        {legend}
      </legend>
      <div className={cards ? styles.segCards : styles.segPills}>
        {options.map((o) => (
          <label key={o.value} className={styles.seg}>
            <input type="radio" name={name} value={o.value}
              checked={o.value === value}
              onChange={() => onChange(o.value)} />
            <span className={styles.segFace}>
              <span>{o.label}</span>
              {o.sub && <span className={styles.segSub}>{o.sub}</span>}
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
