#!/usr/bin/env python3
"""Rerun Stage II v7.1 from the prepared ge1/ge2/ge3 masks saved inside this package.

The original Stage II driver read new_mbz3 *_ge14.npz from the with-TTA output tree.
Those files are not in this package. The aligned prepared masks written by that
driver are kept under outputs/stage2_v71_new_mbz3_vote2/runs_882/<case>/prepared/.
This script feeds those masks, plus the raw image, to the same refine.py and
evaluate.py, and writes only under repro_runs/. It never writes into the archived
outputs, which are hard links to the original runs.
"""
from __future__ import annotations
# Rerun Stage II from prepared ge1/ge2/ge3 without Stage I npz tree.
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
CODE = PKG / "code" / "stage2"
# Archived Stage II runs with <case>/prepared/{ge1,ge2,ge3}.nii.gz and result.json.
# Default <repo>/outputs/stage2_v71_new_mbz3_vote2/runs_882; override with --arch or SEGVOT_STAGE2_ARCHIVE.
ARCH = Path(os.environ["SEGVOT_STAGE2_ARCHIVE"]) if os.environ.get("SEGVOT_STAGE2_ARCHIVE") else PKG / "outputs" / "stage2_v71_new_mbz3_vote2" / "runs_882"
sys.path.insert(0, str(CODE))
from image_io import load

def raw_paths(meta, raw_root: Path):
    ds = meta["dataset"]
    oid = meta["original"]
    if ds == "LiTS":
        num = oid.replace("liver_", "")
        img = raw_root / "LiTS" / "Task03_Liver" / "imagesTr" / f"liver_{num}.nii.gz"
        gt = raw_root / "LiTS" / "Task03_Liver" / "labelsTr" / f"liver_{num}.nii.gz"
        if not img.exists():
            img = raw_root / "LiTS" / "Task03_Liver" / "imagesTr" / f"liver_{int(num)}.nii.gz"
            gt = raw_root / "LiTS" / "Task03_Liver" / "labelsTr" / f"liver_{int(num)}.nii.gz"
        return img, gt
    if ds in ("AMOS_CT", "AMOS_MRI"):
        for sp in ("Tr", "Va", "Ts"):
            img = raw_root / "AMOS22" / f"images{sp}" / f"{oid}.nii.gz"
            gt = raw_root / "AMOS22" / f"labels{sp}" / f"{oid}.nii.gz"
            if img.exists():
                return img, gt
        raise FileNotFoundError(oid)
    if ds == "MM-WHS":
        base = raw_root / "MM-WHS"
        return base / f"{oid}_image.nii.gz", base / f"{oid}_label.nii.gz"
    raise RuntimeError(ds)

def same_mask(a: Path, b: Path) -> bool:
    if not a.exists() or not b.exists():
        return False
    xa = load(a).array > 0
    xb = load(b).array > 0
    return xa.shape == xb.shape and bool(np.array_equal(xa, xb))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--raw-root", default=os.environ.get("REPRO_RAW_ROOT", os.environ.get("SEGVOT_RAW_ROOT", str(PKG / "data"))))
    ap.add_argument("--out", default=str(PKG / "repro_runs" / "stage2_v71"))
    ap.add_argument("--arch", default=str(ARCH), help="archived runs_882 directory (default: SEGVOT_STAGE2_ARCHIVE or <repo>/outputs/stage2_v71_new_mbz3_vote2/runs_882)")
    args = ap.parse_args()
    raw_root = Path(args.raw_root)
    out_root = Path(args.out)
    arch = Path(args.arch)
    cases = sorted(p.name for p in arch.iterdir() if p.is_dir()) if args.all else args.case
    if not cases:
        raise SystemExit("pass --case ID or --all")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="", OPENCV_NUM_THREADS="1", NUMEXPR_NUM_THREADS="2")
    rows = []
    for case in cases:
        src = arch / case
        meta = json.loads((src / "result.json").read_text())
        prep = src / "prepared"
        dst = out_root / case
        pred = dst / "predictions"
        pred.mkdir(parents=True, exist_ok=True)
        img, gt = raw_paths(meta, raw_root)
        if meta.get("status") != "ok":
            rows.append({"case_id": case, "status": meta.get("status"), "note": "archived failure; original policy keeps Vote2"})
            print(case, "skip_fail", meta.get("status"), flush=True)
            continue
        cmd = [sys.executable, str(CODE / "refine.py"),
               "--image", str(img),
               "--ge1", str(prep / "ge1.nii.gz"),
               "--ge2", str(prep / "ge2.nii.gz"),
               "--ge3", str(prep / "ge3.nii.gz"),
               "--config", str(prep / "config.json"),
               "--out", str(pred)]
        r = subprocess.run(cmd, cwd=str(CODE), capture_output=True, text=True, env=env)
        (dst / "refine_stdout.txt").write_text(r.stdout)
        (dst / "refine_stderr.txt").write_text(r.stderr)
        if r.returncode != 0:
            rows.append({"case_id": case, "status": "refine_fail", "error": (r.stderr or r.stdout)[-500:]})
            print(case, "refine_fail", flush=True)
            continue
        labels = [str(x) for x in meta.get("gt_labels") or []]
        ecmd = [sys.executable, str(CODE / "evaluate.py"), "--predictions", str(pred), "--gt", str(gt), "--csv", str(dst / "metrics.csv")]
        if labels:
            ecmd[ecmd.index("--csv"):ecmd.index("--csv")] = []
            ecmd.extend(["--gt-labels", *labels])
        er = subprocess.run(ecmd, cwd=str(CODE), capture_output=True, text=True, env=env)
        (dst / "eval_stdout.txt").write_text(er.stdout)
        (dst / "eval_stderr.txt").write_text(er.stderr)
        cmp = {}
        for name in ("refined", "main_A", "aux_B", "anchors", "ge2"):
            cmp[name] = same_mask(pred / f"{name}.nii.gz", src / "predictions" / f"{name}.nii.gz")
        row = {"case_id": case, "status": "ok" if er.returncode == 0 else "eval_fail", "mask_equal": cmp}
        rows.append(row)
        print(json.dumps(row), flush=True)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "rerun_compare.json").write_text(json.dumps(rows, indent=2))

if __name__ == "__main__":
    main()
