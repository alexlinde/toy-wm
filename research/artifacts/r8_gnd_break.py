"""R8 pilot GND (amendment #35): where arm GND loses rows against arm F — by seed, census, goal, object, failure shape. cwd = repo root, PYTHONPATH=."""
import sys, json, collections; sys.path.insert(0,'scripts')
import r6_read as r6
SEEDS=(0,1,2); CENS={"f5":"heldout_f5","rec":"heldout_rec"}
def load(root):
    D={}
    for k,n in CENS.items():
        for s in SEEDS:
            for sid,rec in r6.load_cell(f"{root}/base_s{s}/{n}",True).items():
                D[(k,s,sid)]=(bool(r6.view_excl(rec)),rec["row"])
    return D
F=load("runs/bind/F"); G=load("runs/bind/GND")
tr=[k for k in F if not F[k][1]["heldout"]]
print("trained by census x seed (F / GND):")
for c in CENS:
    for s in SEEDS:
        ks=[k for k in tr if k[0]==c and k[1]==s]
        print(f"  {c} s{s}: {sum(F[k][0] for k in ks)} / {sum(G[k][0] for k in ks)} of {len(ks)}")
def goal(r): return "ped" if r["band"].endswith("-ped") else "tile"
def obj(r): return r["band"].split("-")[0]
for name,fn in (("goal",goal),("obj",obj)):
    print(f"trained by {name} (F / GND of n; +arm_only/-ref_only):")
    for c in CENS:
        cnt=collections.defaultdict(lambda:[0,0,0,0,0])
        for k in tr:
            if k[0]!=c: continue
            v=cnt[fn(F[k][1])]; v[0]+=F[k][0]; v[1]+=G[k][0]; v[2]+=1; v[3]+=(G[k][0] and not F[k][0]); v[4]+=(F[k][0] and not G[k][0])
        for g,v in sorted(cnt.items()): print(f"  {c} {g}: {v[0]} / {v[1]} of {v[2]}  +{v[3]}/-{v[4]}")
print("trained by band, losses only (band: F/GND of n):")
cnt=collections.defaultdict(lambda:[0,0,0])
for k in tr:
    v=cnt[F[k][1]["band"]]; v[0]+=F[k][0]; v[1]+=G[k][0]; v[2]+=1
for b,v in sorted(cnt.items(), key=lambda x:x[1][1]-x[1][0])[:10]: print(f"  {b}: {v[0]} / {v[1]} of {v[2]}")
print("GND trained failures: termination x final_dist bucket, and where")
def shape(r):
    moved=abs(r["final_dist"]-r["initial_dist"])>1.0
    fd=r["final_dist"]
    return (r["termination"], "never moved" if not moved else ("<=10u" if fd<=10 else ">10u"))
for nm,D in (("F",F),("GND",G)):
    for c in CENS:
        cc=collections.Counter(shape(D[k][1]) for k in tr if k[0]==c and not D[k][0])
        print(f"  {nm} {c}: {dict(cc)}")
# final dist distribution of GND trained failures
fd=sorted(round(G[k][1]["final_dist"],1) for k in tr if not G[k][0])
print("GND trained-failure final_dist:", fd)
fd=sorted(round(F[k][1]["final_dist"],1) for k in tr if not F[k][0])
print("F trained-failure final_dist:", fd)
# hold-outs
ho=[k for k in F if F[k][1]["heldout"]]
cnt=collections.defaultdict(lambda:[0,0,0])
for k in ho:
    v=cnt[(k[0],F[k][1]["band"])]; v[0]+=F[k][0]; v[1]+=G[k][0]; v[2]+=1
print("hold-outs (census, band): F / GND of n")
for b,v in sorted(cnt.items()): print(f"  {b}: {v[0]} / {v[1]} of {v[2]}")
print("near-miss blue-ped per seed F/GND:", [(s, sum(F[k][0] for k in ho if k[0]=='rec' and k[1]==s and F[k][1]['band']=='blue-ped'), sum(G[k][0] for k in ho if k[0]=='rec' and k[1]==s and G[k][1]['band']=='blue-ped')) for s in SEEDS])
print("GND near-miss blue-ped failures:", [(k[1], G[k][1]['termination'], G[k][1]['initial_dist'], round(G[k][1]['final_dist'],1)) for k in ho if k[0]=='rec' and G[k][1]['band']=='blue-ped' and not G[k][0]])
print("GND f5 blue-ped failure:", [(k[1], k[2][:8], G[k][1]['termination'], G[k][1]['initial_dist'], round(G[k][1]['final_dist'],1)) for k in ho if k[0]=='f5' and G[k][1]['band']=='blue-ped' and not G[k][0]])
# time to success
import statistics
for nm,D in (("F",F),("GND",G)):
    ts=[D[k][1]["t_success"] for k in tr if D[k][0] and D[k][1]["t_success"]>=0]
    print(nm,"median t_success trained", statistics.median(ts), "p90", sorted(ts)[int(.9*len(ts))])
