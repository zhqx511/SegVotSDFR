#!/usr/bin/env python3
"""Derive SDF and its zero level set from saved masks.

The archived v7.1 runs set save_fields=false, so no SDF volume was written.
These files are derived afterwards from the saved masks with the same sdf()
used by v7.1 (guarded_sdf.core.sdf). They are not original run artifacts.
The internal refined field is not an exact SDF and cannot be recovered.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "code" / "stage2"))
from image_io import load, write
from guarded_sdf.core import sdf, surface

def derive(mask_path: Path, out_dir: Path, stem: str):
    vol = load(mask_path)
    mask = np.asarray(vol.array) > 0
    spacing = tuple(float(x) for x in vol.spacing)
    field = sdf(mask, spacing)
    surf = surface(mask).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    write(out_dir / f"{stem}_sdf.nii.gz", field, vol)
    write(out_dir / f"{stem}_sdf0_surface.nii.gz", surf, vol)
    return {
        "source_mask": str(mask_path),
        "spacing": list(spacing),
        "mask_voxels": int(mask.sum()),
        "surface_voxels": int(surf.sum()),
        "sdf_min": float(field.min()) if field.size else None,
        "sdf_max": float(field.max()) if field.size else None,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(PKG / "outputs" / "stage2_v71_new_mbz3_vote2" / "runs_882"))
    ap.add_argument("--out", default=str(PKG / "outputs" / "derived_sdf0_v71"))
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    runs = Path(args.runs)
    out = Path(args.out)
    cases = sorted(p.name for p in runs.iterdir() if p.is_dir()) if args.all else args.case
    rows = []
    for case in cases:
        src = runs / case
        pred = src / "predictions"
        refined = pred / "refined.nii.gz"
        ge2 = pred / "ge2.nii.gz"
        if not refined.exists():
            refined = src / "prepared" / "ge2.nii.gz"
            note = "no refined mask; derived from prepared Vote2 (fail fallback)"
        else:
            note = "derived from predictions/refined.nii.gz"
        rec = {"case_id": case, "note": note}
        rec["refined"] = derive(refined, out / case, "refined")
        if ge2.exists():
            rec["vote2"] = derive(ge2, out / case, "vote2")
        rows.append(rec)
        print(case, note, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({
        "derived": True,
        "original_runs_saved_fields": False,
        "sdf": "guarded_sdf.core.sdf, negative inside, millimetres",
        "sdf0_surface": "mask voxels on the inside boundary, surface() in guarded_sdf.core",
        "n": len(rows),
        "cases": rows,
    }, indent=2))

if __name__ == "__main__":
    main()
