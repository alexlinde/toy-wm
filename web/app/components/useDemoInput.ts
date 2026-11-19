"use client";

/**
 * Driving the gripper in demonstrate mode: pointer (mouse, touch, pen)
 * and keyboard input on the scene canvas, written into a DemoInput the
 * Viewer's driver reads once per control step (lib/demo.ts turns it into
 * the action). Nothing here steps the world.
 *
 * Pointer: while pressed, the target is the pointer (world units);
 * released, none. Touch does not scroll the page on the canvas in this
 * mode (touch-action: none). Keyboard (the canvas is focusable): arrows
 * held move (Shift: slow), Space toggles the grip.
 */

import {
  CanvasHTMLAttributes, KeyboardEvent, PointerEvent, RefObject, useCallback,
  useRef,
} from "react";
import { canvasToWorld } from "../../lib/drag";
import { DemoInput, Keys, Pt, noKeys } from "../../lib/demo";

const KEY_DIR: Record<string, keyof Keys> = {
  ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down" };

export function useDemoInput({ inputRef, canvasRef, onGrip }: {
  inputRef: RefObject<DemoInput>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  /** Space: toggle the grip */
  onGrip: () => void;
}): CanvasHTMLAttributes<HTMLCanvasElement> {
  const pointerRef = useRef<number | null>(null);

  const worldPt = useCallback((x: number, y: number): Pt | null => {
    const c = canvasRef.current;
    if (!c) return null;
    const r = c.getBoundingClientRect();
    return canvasToWorld(x - r.left - c.clientLeft, y - r.top - c.clientTop,
                         c.clientWidth, c.clientHeight);
  }, [canvasRef]);

  const onPointerDown = (e: PointerEvent<HTMLCanvasElement>) => {
    const p = worldPt(e.clientX, e.clientY);
    if (e.button !== 0 || !p) return;
    e.preventDefault();
    e.currentTarget.focus({ preventScroll: true });
    e.currentTarget.setPointerCapture(e.pointerId);
    pointerRef.current = e.pointerId;
    inputRef.current.target = p;
  };
  const onPointerMove = (e: PointerEvent<HTMLCanvasElement>) => {
    if (pointerRef.current !== e.pointerId) return;
    const p = worldPt(e.clientX, e.clientY);
    if (p) inputRef.current.target = p;
  };
  const onPointerEnd = (e: PointerEvent<HTMLCanvasElement>) => {
    if (pointerRef.current !== e.pointerId) return;
    pointerRef.current = null;
    inputRef.current.target = null;
  };
  const onKeyDown = (e: KeyboardEvent<HTMLCanvasElement>) => {
    const inp = inputRef.current;
    inp.slow = e.shiftKey;
    if (e.key === " ") {
      e.preventDefault();
      if (!e.repeat) onGrip();
      return;
    }
    const d = KEY_DIR[e.key];
    if (d) {
      e.preventDefault();
      inp.keys[d] = true;
    }
  };
  const onKeyUp = (e: KeyboardEvent<HTMLCanvasElement>) => {
    const inp = inputRef.current;
    inp.slow = e.shiftKey;
    const d = KEY_DIR[e.key];
    if (d) inp.keys[d] = false;
  };
  const onBlur = () => {
    const inp = inputRef.current;
    inp.keys = noKeys();
    inp.slow = false;
    inp.target = null;
    pointerRef.current = null;
  };

  return {
    onPointerDown, onPointerMove, onPointerUp: onPointerEnd,
    onPointerCancel: onPointerEnd, onLostPointerCapture: onPointerEnd,
    onKeyDown, onKeyUp, onBlur,
    style: { cursor: "crosshair", touchAction: "none" },
  };
}
