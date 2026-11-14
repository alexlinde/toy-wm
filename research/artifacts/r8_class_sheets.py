"""Eyes check for the stall / overshoot labels: 8 episodes per class, 12 frames each (t=0, then 11 over the last 60 steps)."""
import glob, json, sys, random
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, sys.argv[1]); out_dir = sys.argv[2]
import classes as K
from toy_wm.data.collect import any_scene_from_dict
rows = []
for d in ("heldout_f4", "heldout_rec", "heldout_x2"):
    for s in (0, 1, 2):
        for p in sorted(glob.glob(f"runs/r7c/p2b/take_s{s}/{d}/*.npz")):
            z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"]))
            if m["success"] or "o1_tile_b" in m["band"]: continue
            prs, _ = K.pairs_of(any_scene_from_dict(m["scene"])); pv = z["priv_state"]
            r = max((K.classify(pv, t, gx) for t, gx in prs), key=lambda q: abs(q["dend"]))
            stall = r["obj_range"] < 1.0; over = r["end"] == "past"
            rows.append((p, m["band"], stall, over, r))
random.Random(0).shuffle(rows)
def sheet(sel, name):
    U = 3; W = 64 * U; img = Image.new("RGB", (12 * W, len(sel) * (W + 14)), (0, 0, 0)); dr = ImageDraw.Draw(img)
    for i, (p, band, stall, over, r) in enumerate(sel):
        obs = np.load(p, allow_pickle=True)["obs"]; T = len(obs) - 1
        ts = [0] + [int(x) for x in np.linspace(max(0, T - 60), T, 11)]
        for j, t in enumerate(ts):
            fr = Image.fromarray(obs[t]).resize((W, W), Image.NEAREST); img.paste(fr, (j * W, i * (W + 14) + 14))
            dr.text((j * W + 2, i * (W + 14) + 1), f"t={t}", fill=(200, 200, 200))
        dr.text((2 * W, i * (W + 14) + 1), f"{band} d0={r['d0']:.1f} dend={r['dend']:.1f} range50={r['obj_range']:.2f} stall={stall} over={over}", fill=(255, 220, 120))
    img.save(f"{out_dir}/{name}.png"); print(name, len(sel))
sheet([x for x in rows if x[2] and not x[3]][:8], "stall")
sheet([x for x in rows if x[3]][:8], "overshoot")
sheet([x for x in rows if not x[2] and not x[3]][:8], "neither")
print("counts: stall", sum(x[2] for x in rows), "over", sum(x[3] for x in rows), "both", sum(x[2] and x[3] for x in rows), "neither", sum((not x[2]) and (not x[3]) for x in rows), "n", len(rows))
