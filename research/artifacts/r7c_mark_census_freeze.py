"""Freeze MARK's Phase 0 per-scene census (exploit-excluded) so reads no longer need the retired marker code.
Run at 8f7b6c7: python freeze_mark.py <runs_root> <out.json>"""
import json, sys
sys.path.insert(0, "scripts")
import r6_read as r6
root, out = sys.argv[1], sys.argv[2]
d = {}
for f in ("f4", "rec"):
    d[f] = {}
    for s in (0, 1, 2):
        for sid, rec in r6.load_cell(f"{root}/r7c/p0/mark_s{s}/heldout_{f}", True).items():
            d[f][f"{s}|{sid}"] = [int(r6.view_excl(rec)), rec["row"]["band"], int(rec["exploit"])]
json.dump({"source": "runs/r7c/p0/mark_s{0,1,2}/heldout_{f4,rec}, code 8f7b6c7", "census": d}, open(out, "w"))
print({f: [sum(v[0] for v in d[f].values()), len(d[f])] for f in d})
