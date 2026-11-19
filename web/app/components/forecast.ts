import { World } from "../../lib/episode";
import { ARENA_U, HI_PER_U, OBJECT_COLORS } from "../../lib/raster";
import { objectHalfWidth } from "../../lib/scenes";
import { Scene4Spec } from "../../lib/scenes4";
import { ForecastView } from "../../lib/wm";

/** Hollow outlines where the world model expects each object it sees
 * (its own presence > 0.5) after the 8 steps of the current plan, in the
 * object's colour over a dark halo. The shape and size are the scene's
 * object of that colour (drawing only; nothing here reaches a model). */
export function drawForecast(ctx: CanvasRenderingContext2D, w: World,
                             s: Scene4Spec, v: ForecastView): void {
  ctx.save();
  for (let c = 0; c < v.presence.length; c++) {
    if (!(v.presence[c] > 0.5)) continue;
    const slot = s.objects.findIndex((o) => o.colorIdx === c);
    const b = slot >= 0 ? w.engine.bodies[slot] : null;
    const shape = b ? b.shape : "ball";
    const half = b ? b.half : objectHalfWidth("ball");
    const [x, z] = v.after.slots[c];
    const cx = x * HI_PER_U, cy = (ARENA_U - z) * HI_PER_U;
    const r = half * HI_PER_U;
    const [cr, cg, cb] = OBJECT_COLORS[c];
    for (const [colour, width] of [["rgba(0,0,0,0.7)", 4],
                                   [`rgb(${cr},${cg},${cb})`, 2]] as const) {
      ctx.strokeStyle = colour;
      ctx.lineWidth = width;
      ctx.beginPath();
      if (shape === "ball") ctx.arc(cx, cy, r, 0, 2 * Math.PI);
      else ctx.rect(cx - r, cy - r, 2 * r, 2 * r);
      ctx.stroke();
    }
  }
  ctx.restore();
}
