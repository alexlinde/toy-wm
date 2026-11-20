import { World } from "../../lib/episode";
import { ARENA_U, HI_PER_U, OBJECT_COLORS } from "../../lib/raster";
import { Shape, objectHalfWidth } from "../../lib/scenes";
import { Scene4Spec } from "../../lib/scenes4";
import { ForecastView } from "../../lib/wm";

/** What to draw of a re-plan's forecast: `all`, the chosen plan's
 * forecast for every object ("Show forecast"); `candidates`, the
 * instructed object under each candidate plan ("Look ahead"). */
export interface ForecastShow {
  all: boolean;
  candidates: boolean;
}

const HALO = "rgba(0,0,0,0.7)";
const FAINT_ALPHA = 0.45;

function outline(ctx: CanvasRenderingContext2D, shape: Shape, x: number,
                 z: number, half: number,
                 strokes: readonly (readonly [string, number])[]): void {
  const cx = x * HI_PER_U, cy = (ARENA_U - z) * HI_PER_U;
  const r = half * HI_PER_U;
  for (const [colour, width] of strokes) {
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.beginPath();
    if (shape === "ball") ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    else ctx.rect(cx - r, cy - r, 2 * r, 2 * r);
    ctx.stroke();
  }
}

/** Hollow outlines where the world model expects objects it sees (its own
 * presence > 0.5) after the 8 steps of the plan about to run: the chosen
 * plan in the object's colour over a dark halo; with `candidates`, the
 * instructed object under each plan not chosen as a thin faint outline.
 * The shape and size are the scene's object of that colour (drawing only;
 * nothing here reaches a model). */
export function drawForecast(ctx: CanvasRenderingContext2D, w: World,
                             s: Scene4Spec, v: ForecastView,
                             show: ForecastShow): void {
  const bodyOf = (c: number): { shape: Shape; half: number } => {
    const slot = s.objects.findIndex((o) => o.colorIdx === c);
    const b = slot >= 0 ? w.engine.bodies[slot] : null;
    return b ? { shape: b.shape, half: b.half }
      : { shape: "ball", half: objectHalfWidth("ball") };
  };
  const full = (c: number) => {
    const { shape, half } = bodyOf(c);
    const [cr, cg, cb] = OBJECT_COLORS[c];
    const [x, z] = v.after.slots[c];
    outline(ctx, shape, x, z, half,
            [[HALO, 4], [`rgb(${cr},${cg},${cb})`, 2]]);
  };
  ctx.save();
  const ic = show.candidates ? v.instructed : null;
  const cands = ic !== null && v.presence[ic] > 0.5 ? v.candidates : null;
  if (ic !== null && cands) {
    const { shape, half } = bodyOf(ic);
    const [cr, cg, cb] = OBJECT_COLORS[ic];
    const faint = `rgba(${cr},${cg},${cb},${FAINT_ALPHA})`;
    cands.forEach(([x, z], j) => {
      if (j !== v.chosen) outline(ctx, shape, x, z, half, [[faint, 1]]);
    });
  }
  if (show.all) {
    for (let c = 0; c < v.presence.length; c++) {
      if (v.presence[c] > 0.5) full(c);
    }
  } else if (ic !== null && cands) {
    full(ic);
  }
  ctx.restore();
}
