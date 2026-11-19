"use client";

/**
 * Dragging objects on the scene canvas: pointer (mouse, touch, pen) and
 * keyboard. The geometry lives in lib/drag.ts; this hook turns input
 * into kinematic moves of the held object and tells the Viewer when an
 * object is picked up and put down (the Viewer holds the world still in
 * between and settles it after a drop).
 *
 * Touch: the page still scrolls when a finger starts on empty canvas. A
 * non-passive touchstart listener cancels scrolling only when the touch
 * starts on an object; pointer capture then keeps the drag on the canvas.
 *
 * Keyboard (the canvas is focusable): Space picks up an object (again,
 * before moving it, for the other one; after moving it, puts it down),
 * arrows move it KEY_STEP (Shift: KEY_STEP_BIG), Enter / Escape / blur
 * put it down.
 */

import {
  CanvasHTMLAttributes, KeyboardEvent, PointerEvent, RefObject, useCallback,
  useEffect, useRef, useState,
} from "react";
import {
  KEY_STEP, KEY_STEP_BIG, MOUSE_SLOP, Pt, TOUCH_SLOP, canvasToWorld, dragTo,
  hitTest,
} from "../../lib/drag";
import { overlapsAt, placeBody, releaseLatch } from "../../lib/engine";
import { World } from "../../lib/episode";
import { ARENA_U, HI_PER_U } from "../../lib/raster";
import { OBJ_COLOR_NAMES } from "../../lib/scenes4";
import { UI } from "../content";

export interface Held {
  slot: number;
  via: "pointer" | "key";
  pointerId: number | null;
  /** grab point minus the object's centre, u */
  off: Pt;
  /** where the object is held, u */
  pos: Pt;
  /** the first move has been made (the object left the gripper) */
  started: boolean;
  /** the world changed: it moved, or left the gripper */
  moved: boolean;
}

/** The colour and shape words of an object. */
export function objectName(w: World, slot: number): [string, string] {
  return [OBJ_COLOR_NAMES[w.scene.objects[slot].colorIdx],
          w.scene.objects[slot].shape];
}

/** Draw a ring around the held object on the scene canvas. */
export function outlineHeld(ctx: CanvasRenderingContext2D, w: World,
                            slot: number): void {
  const b = w.engine.bodies[slot];
  const cx = b.x * HI_PER_U, cy = (ARENA_U - b.z) * HI_PER_U;
  const r = (b.half + 1.2) * HI_PER_U;
  ctx.save();
  for (const [colour, width] of [["#000000", 5], ["#ffffff", 2]] as const) {
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.beginPath();
    if (b.shape === "ball") ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    else ctx.rect(cx - r, cy - r, 2 * r, 2 * r);
    ctx.stroke();
  }
  ctx.restore();
}

export function useSceneDrag({
  heldRef, worldRef, canvasRef, repaint, onPick, onDrop,
}: {
  /** the held object (owned by the caller, which draws its outline) */
  heldRef: RefObject<Held | null>;
  worldRef: RefObject<World | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  repaint: () => void;
  onPick: (slot: number) => void;
  /** `moved`: the world changed while it was held */
  onDrop: (slot: number, moved: boolean) => void;
}) {
  const lastKeyRef = useRef(-1);
  const [announce, setAnnounce] = useState("");
  const [cursor, setCursor] = useState("default");

  const worldPt = useCallback((x: number, y: number): Pt | null => {
    const c = canvasRef.current;
    if (!c) return null;
    const r = c.getBoundingClientRect();
    return canvasToWorld(x - r.left - c.clientLeft, y - r.top - c.clientTop,
                         c.clientWidth, c.clientHeight);
  }, [canvasRef]);

  const pick = useCallback((slot: number, via: Held["via"],
                            pointerId: number | null, p: Pt | null) => {
    const w = worldRef.current as World;
    const b = w.engine.bodies[slot];
    heldRef.current = {
      slot, via, pointerId, pos: { x: b.x, z: b.z },
      off: p ? { x: p.x - b.x, z: p.z - b.z } : { x: 0, z: 0 },
      started: false, moved: false };
    onPick(slot);
    setAnnounce(UI.pickedUp(...objectName(w, slot)));
    repaint();
  }, [onPick, repaint, worldRef]);

  const moveTo = useCallback((target: Pt) => {
    const h = heldRef.current, w = worldRef.current;
    if (!h || !w) return;
    const eng = w.engine;
    if (!h.started) {
      h.started = true;
      if (eng.latchedIdx === h.slot) {
        releaseLatch(eng, h.slot);
        h.moved = true;
      }
    }
    const p = dragTo(eng, h.slot, target);
    if (p.x !== h.pos.x || p.z !== h.pos.z) h.moved = true;
    h.pos = p;
    repaint();
  }, [repaint, worldRef]);

  const drop = useCallback(() => {
    const h = heldRef.current, w = worldRef.current;
    if (!h) return;
    heldRef.current = null;
    if (w) setAnnounce(UI.putDown(...objectName(w, h.slot)));
    setCursor("default");
    repaint();
    onDrop(h.slot, h.moved);
  }, [onDrop, repaint, worldRef]);

  /** After a world step that ran while an object was held (a step already
   * in flight when it was picked up): keep it where it is held, out of
   * the gripper, unless the step moved something into that place. */
  const fixAfterStep = useCallback(() => {
    const h = heldRef.current, w = worldRef.current;
    if (!h || !w) return;
    const eng = w.engine;
    const b = eng.bodies[h.slot];
    if (!h.started) {
      h.pos = { x: b.x, z: b.z };
      return;
    }
    releaseLatch(eng, h.slot);
    if (overlapsAt(eng, h.slot, h.pos.x, h.pos.z)) h.pos = { x: b.x, z: b.z };
    placeBody(eng, h.slot, h.pos.x, h.pos.z);
  }, [worldRef]);

  /** A new scene: nothing is held. */
  const reset = useCallback(() => {
    heldRef.current = null;
    setCursor("default");
  }, []);

  // touch: cancel scrolling only for a touch that starts on an object
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const onStart = (ev: TouchEvent) => {
      const w = worldRef.current, t = ev.touches[0];
      const p = t ? worldPt(t.clientX, t.clientY) : null;
      if (w && p && hitTest(w.engine, p, TOUCH_SLOP) !== null) {
        ev.preventDefault();
      }
    };
    const onMove = (ev: TouchEvent) => {
      if (heldRef.current?.via === "pointer") ev.preventDefault();
    };
    c.addEventListener("touchstart", onStart, { passive: false });
    c.addEventListener("touchmove", onMove, { passive: false });
    return () => {
      c.removeEventListener("touchstart", onStart);
      c.removeEventListener("touchmove", onMove);
    };
  }, [canvasRef, worldPt, worldRef]);

  const onPointerDown = (e: PointerEvent<HTMLCanvasElement>) => {
    const w = worldRef.current, p = worldPt(e.clientX, e.clientY);
    if (e.button !== 0 || !w || !p) return;
    const slot = hitTest(w.engine, p,
                         e.pointerType === "touch" ? TOUCH_SLOP : MOUSE_SLOP);
    if (slot === null) return;
    e.preventDefault();
    if (heldRef.current) drop();
    e.currentTarget.setPointerCapture(e.pointerId);
    pick(slot, "pointer", e.pointerId, p);
    setCursor("grabbing");
  };
  const onPointerMove = (e: PointerEvent<HTMLCanvasElement>) => {
    const h = heldRef.current, w = worldRef.current;
    const p = worldPt(e.clientX, e.clientY);
    if (!w || !p) return;
    if (h && h.via === "pointer" && h.pointerId === e.pointerId) {
      moveTo({ x: p.x - h.off.x, z: p.z - h.off.z });
    } else if (!h && e.pointerType === "mouse") {
      setCursor(hitTest(w.engine, p, MOUSE_SLOP) !== null ? "grab"
        : "default");
    }
  };
  const onPointerEnd = (e: PointerEvent<HTMLCanvasElement>) => {
    const h = heldRef.current;
    if (h && h.via === "pointer" && h.pointerId === e.pointerId) drop();
  };
  const onKeyDown = (e: KeyboardEvent<HTMLCanvasElement>) => {
    const w = worldRef.current;
    if (!w) return;
    const h = heldRef.current;
    if (e.key === " ") {
      e.preventDefault();
      if (h && h.via === "key" && h.moved) { drop(); return; }
      const next = h ? 1 - h.slot : (lastKeyRef.current + 1) % 2;
      if (h) drop();
      lastKeyRef.current = next;
      pick(next, "key", null, null);
      return;
    }
    if (!h || h.via !== "key") return;
    const dir: Record<string, [number, number]> = {
      ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1],
      ArrowDown: [0, -1] };
    const d = dir[e.key];
    if (d) {
      e.preventDefault();
      const step = e.shiftKey ? KEY_STEP_BIG : KEY_STEP;
      moveTo({ x: h.pos.x + d[0] * step, z: h.pos.z + d[1] * step });
    } else if (e.key === "Enter" || e.key === "Escape") {
      e.preventDefault();
      drop();
    }
  };
  const onBlur = () => {
    if (heldRef.current?.via === "key") drop();
  };

  const canvasProps: CanvasHTMLAttributes<HTMLCanvasElement> = {
    onPointerDown, onPointerMove, onPointerUp: onPointerEnd,
    onPointerCancel: onPointerEnd, onLostPointerCapture: onPointerEnd,
    onKeyDown, onBlur, style: { cursor },
  };
  return { canvasProps, announce, fixAfterStep, reset };
}
