/**
 * Closed-loop episode driver: TS physics + TS raster + ONNX policy,
 * mirroring the Python rollout loop (obs BEFORE step; success-hold
 * terminator; T <= tMax).
 */

import { PolicyRunner } from "./policy";
import { C } from "./scenes";
import { AnyScene, goalsOf } from "./scenes2";
import { SuccessTracker, WorldState, initWorld, proprio, step } from "./physics";
import { DrawObject, downsampleToObs, drawScene256, markersFor } from "./raster";

export interface EpisodeStatus {
  t: number;
  dist: number;
  done: boolean;
  success: boolean;
}

export class Episode {
  world: WorldState;
  tracker: SuccessTracker;
  status: EpisodeStatus;
  private scene: AnyScene;
  private tMax: number;

  constructor(scene: AnyScene) {
    this.scene = scene;
    this.world = initWorld(scene);
    this.tracker = new SuccessTracker(scene);
    this.tMax = goalsOf(scene).length > 1 ? C.tMaxTwoStage : C.tMax;
    this.status = { t: 0, dist: this.tracker.dist(this.world), done: false,
                    success: false };
  }

  drawObjects(): DrawObject[] {
    return this.world.objects.map((o) => ({
      shape: o.shape, colorIdx: o.colorIdx, x: o.x, z: o.z, angle: o.angle,
    }));
  }

  render256(): Uint8Array {
    return drawScene256(this.world.effX, this.world.effZ,
      this.world.gripPrev > 0.5, this.drawObjects(), markersFor(this.scene));
  }

  async tick(policy: PolicyRunner): Promise<EpisodeStatus> {
    if (this.status.done) return this.status;
    const obs = downsampleToObs(this.render256());
    const action = await policy.act(obs, proprio(this.world));
    step(this.world, action);
    const success = this.tracker.update(this.world);
    const t = this.world.t;
    this.status = {
      t,
      dist: this.tracker.dist(this.world),
      done: success || t >= this.tMax,
      success,
    };
    return this.status;
  }
}
