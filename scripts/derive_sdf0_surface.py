#!/usr/bin/env python3
"""Write the discrete SDF=0 surface of saved v7.1 masks.

Original v7.1 runs used save_fields=false and did not store SDF volumes.
The surface written here is derived from the saved mask: voxels inside the
mask that touch the background under 6-connectivity, which is the discrete
zero level set of the signed distance. It is not an original run artifact.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "code" / "stage2"))
from image_io import load, write
from guarded_sdf.core import surface

def one(mask_path: Path, dest: Path):
    vol = load(mask_path)
    mask = np.asarray(vol.array) > 0
    surf = surface(mask).astype(np.uint8)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write(dest, surf, vol)
    return int(mask.sum()), int(surf.sum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(PKG / "outputs" / "stage2_v71_new_mbz3_vote2" / "runs_882"))
    ap.add_argument("--out", default=str(PKG / "outputs" / "derived_sdf0_v71"))
    args = ap.parse_args()
    runs = Path(args.runs)
    out = Path(args.out)
    rows = []
    for case_dir in sorted(p for p in runs.iterdir() if p.is_dir()):
        case = case_dir.name
        refined = case_dir / "predictions" / "refined.nii.gz"
        note = "derived from predictions/refined.nii.gz"
        if not refined.exists():
            refined = case_dir / "prepared" / "ge2.nii.gz"
            note = "no refined mask; derived from prepared Vote2 fallback"
        rec = {"case_id": case, "note": note}
        mv, sv = one(refined, out / case / "refined_sdf0_surface.nii.gz")
        rec["refined_mask_voxels"] = mv
        rec["refined_surface_voxels"] = sv
        ge2 = case_dir / "predictions" / "ge2.nii.gz"
        if not ge2.exists():
            ge2 = case_dir / "prepared" / "ge2.nii.gz"
        if ge2.exists():
            mv, sv = one(ge2, out / case / "vote2_sdf0_surface.nii.gz")
            rec["vote2_mask_voxels"] = mv
            rec["vote2_surface_voxels"] = sv
        rows.append(rec)
        print(case, note, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({
        "derived": True,
        "original_runs_saved_fields": False,
        "definition": "inside-boundary voxels of the saved mask, 6-connectivity; discrete SDF=0 surface",
        "n": len(rows),
        "cases": rows,
    }, indent=2))

if __name__ == "__main__":
    main()
