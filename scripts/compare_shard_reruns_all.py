#!/usr/bin/env python3
import json, sys
from pathlib import Path
import numpy as np
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "code" / "stage2"))
from image_io import load
arch_root = PKG / "outputs/stage2_v71_new_mbz3_vote2/runs_882"
rer_root = PKG / "code/stage2/repro_runs/shards"
names = ("refined", "main_A", "aux_B", "anchors", "ge2")
n = eq = bad = 0
bads = []
seen = set()
for pred in sorted(rer_root.glob("out_*/*/predictions")):
    case = pred.parent.name
    if case in seen:
        continue
    if not (pred / "refined.nii.gz").exists():
        continue
    seen.add(case)
    n += 1
    ok = True
    detail = {}
    for name in names:
        a = arch_root / case / "predictions" / f"{name}.nii.gz"
        b = pred / f"{name}.nii.gz"
        if not a.exists() or not b.exists():
            ok = False
            detail[name] = "missing"
            continue
        xa = np.asarray(load(a).array) > 0
        xb = np.asarray(load(b).array) > 0
        same = xa.shape == xb.shape and bool(np.array_equal(xa, xb))
        detail[name] = same
        ok = ok and same
    if ok:
        eq += 1
    else:
        bad += 1
        bads.append({"case_id": case, "detail": detail})
archived_ok = []
archived_fail = []
for p in sorted(arch_root.iterdir()):
    if not p.is_dir():
        continue
    st = json.loads((p / "result.json").read_text()).get("status")
    (archived_ok if st == "ok" else archived_fail).append(p.name)
missing = sorted(set(archived_ok) - seen)
out = {
    "compared": n,
    "equal": eq,
    "bad": bad,
    "bads": bads,
    "archived_ok": len(archived_ok),
    "archived_fail": archived_fail,
    "ok_missing_rerun": missing,
}
dest = PKG / "repro_runs" / "shard_mask_compare_all.json"
dest.write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in out if k != "bads"}))
print("bad_cases", [b["case_id"] for b in bads[:40]])
