"""Failure taxonomy on trained single-instruction cells (f4 + rec), pooled seeds."""
import json, sys, glob, numpy as np
from collections import Counter, defaultdict
def d(a,s,f): return f"runs/r7c/{'p0' if a in ('mark','film','late') else 'p0b'}/{a}_s{s}/heldout_{f}"
arms=("mark","film","filmg","film_j","filmg_j")
out={}
for a in arms:
    C=Counter(); per=defaultdict(Counter); fd=[]
    for s in (0,1,2):
        for f in ("f4","rec"):
            for p in glob.glob(d(a,s,f)+"/*.npz"):
                z=np.load(p, allow_pickle=True); m=json.loads(str(z["meta"]))
                sc=m["scene"] if "scene" in m else m
                band=m.get("band") or sc.get("band")
                if "o1_tile_b" in band: continue
                if m.get("success", m.get("outcome",{}).get("success")): continue
                pv=z["priv_state"]; o=sc["obj_slot"]; g=sc["goal_slot"]
                gx={"tile_a":sc["tile_xa"],"tile_b":sc["tile_xb"],"ped":sc["ped_x"]}[g]
                x0=[pv[0,2+5*i] for i in (0,1)]; x1=[pv[-1,2+5*i] for i in (0,1)]
                mv=[abs(x1[i]-x0[i])>2.0 for i in (0,1)]
                dist=abs(x1[o]-gx)
                # where did the commanded object end relative to other destinations
                others={k:v for k,v in (("tile_a",sc["tile_xa"]),("tile_b",sc["tile_xb"]),("ped",sc["ped_x"])) if k!=g}
                at_other=[k for k,v in others.items() if abs(x1[o]-v)<=4.0]
                if mv[o] and not mv[1-o]: t="right obj, wrong dest" if at_other else ("right obj, near miss <=6" if dist<=6 else "right obj, stranded")
                elif mv[1-o] and not mv[o]: t="wrong obj only"
                elif mv[0] and mv[1]: t="both moved"
                else: t="nothing moved" + (" (near miss <=6)" if dist<=6 else "")
                C[t]+=1; per[f+":"+band][t]+=1; fd.append(dist)
    out[a]={"total":sum(C.values()),"types":dict(C),"by":{k:dict(v) for k,v in per.items()}}
    print(a, sum(C.values()), dict(C.most_common()))
    for k in sorted(per):
        if sum(per[k].values())>=8: print("    ",k,dict(per[k].most_common()))
json.dump(out, open(sys.argv[1],"w"), indent=1)
