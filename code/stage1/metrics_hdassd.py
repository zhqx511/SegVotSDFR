#!/usr/bin/env python3
"""Stage I scorer: Dice, HD95 and ASSD for the four models and the nested votes.

Reads the ge14 npz written by the case worker, and reads ground truth from the
same paths the worker used. Metrics use medpy (connectivity=1, spacing from the
GT NIfTI in zyx millimetres). Ground truth is used only for evaluation.
"""
from __future__ import annotations

# Paper mapping: Stage I - Sec. 4.3 evaluation metrics (Dice / HD95 / ASSD) for the four arms and nested votes. Upstream file: code/stage1/t227u_hdassd.py.
import argparse, csv, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

EXP = Path(os.environ["SEGVOT_ROOT"]) if "SEGVOT_ROOT" in os.environ else Path(__file__).resolve().parents[2]
# Same Stage I output root as case_worker.py / fleet.py.
STAGE1_OUT = Path(os.environ["SEGVOT_STAGE1_OUT"]) if os.environ.get("SEGVOT_STAGE1_OUT") else (EXP / "outputs" / "stage1_new_mbz3_with_tta")
OUT = STAGE1_OUT / "new_mbz3"
EVAL = Path(os.environ["SEGVOT_STAGE1_EVAL"]) if os.environ.get("SEGVOT_STAGE1_EVAL") else (EXP / "outputs" / "stage1_eval")
SYS_WORKER = EXP / "code" / "stage1"
if str(SYS_WORKER) not in sys.path:
    sys.path.insert(0, str(SYS_WORKER))

MASKS = ("sax2d", "sax3d", "lax2d", "lax3d", "ge1", "ge2", "ge3", "ge4")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def dice(p, g):
    p = np.asarray(p, bool)
    g = np.asarray(g, bool)
    if g.sum() == 0:
        return float("nan")
    inter = int(np.logical_and(p, g).sum())
    return 2.0 * inter / max(int(p.sum() + g.sum()), 1)


def hd95_mm(pred, gt, spacing_zyx):
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    if pred.sum() == 0 or gt.sum() == 0:
        return None
    try:
        from medpy.metric.binary import hd95
        return float(hd95(pred, gt, voxelspacing=tuple(spacing_zyx), connectivity=1))
    except Exception:
        return None


def assd_mm(pred, gt, spacing_zyx):
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    if pred.sum() == 0 or gt.sum() == 0:
        return None
    try:
        from medpy.metric.binary import assd
        return float(assd(pred, gt, voxelspacing=tuple(spacing_zyx), connectivity=1))
    except Exception:
        return None


def spacing_zyx_from_sitk(img):
    sp = img.GetSpacing()
    return (float(sp[2]), float(sp[1]), float(sp[0]))


def find_npz(case_dir: Path):
    hits = list(case_dir.glob("*_ge14.npz"))
    if not hits:
        hits = list(case_dir.glob("*.npz"))
    if not hits:
        raise FileNotFoundError(f"no ge14 npz in {case_dir}")
    return hits[0]


def score_one(case_id: str):
    case_dir = OUT / "cases" / case_id
    sc = json.loads((case_dir / "score.json").read_text())
    rec = {
        "case_id": case_id,
        "dataset": sc.get("dataset"),
        "organ": sc.get("organ"),
        "slot": sc.get("slot"),
        "status": sc.get("status"),
        "label_path": sc.get("label_path"),
        "spacing_zyx": sc.get("spacing_zyx"),
        "exception": None,
        "scored_at": now(),
    }
    for k in MASKS:
        rec[f"{k}_dice"] = sc.get(f"{k}_dice")
        rec[f"{k}_hd95"] = None
        rec[f"{k}_assd"] = None
    if sc.get("status") != "ok":
        rec["exception"] = f"src_status={sc.get('status')}"
        return rec
    import case_worker as W
    rows = {r["case_id"]: r for r in W.load_all_ref()}
    if case_id not in rows:
        rec["exception"] = "UNKNOWN_CASE"
        rec["status"] = "failed"
        return rec
    row = rows[case_id]
    if row["dataset"] == "MM-WHS":
        mmap_csv, mmap_vol = W.load_mmwhs_map()
        mr = mmap_csv[case_id]
        original = mr["mmwhs_case"]
        lab_p = W.MMWHS / f"{original}_label.nii.gz"
        lab_img = sitk.ReadImage(str(lab_p))
        lab_arr = sitk.GetArrayFromImage(lab_img)
        raw_id, _nn = W.ORGAN_MAP[mr["organ"]]
        gt_bin = lab_arr == raw_id
        spacing = spacing_zyx_from_sitk(lab_img)
        rec["label_path"] = str(lab_p)
    else:
        meta = W.ts_and_data(row)
        lab_img = sitk.ReadImage(str(meta["lab"]))
        gt_bin = W.gt_bin_from(lab_img, meta)
        spacing = spacing_zyx_from_sitk(lab_img)
        rec["label_path"] = str(meta["lab"])
    rec["spacing_zyx"] = [float(x) for x in spacing]
    z = np.load(find_npz(case_dir))
    for k in MASKS:
        if k not in z.files:
            rec["exception"] = f"missing_mask_{k}"
            rec["status"] = "failed"
            return rec
        pred = np.asarray(z[k]) > 0
        rec[f"{k}_dice"] = float(dice(pred, gt_bin))
        rec[f"{k}_hd95"] = hd95_mm(pred, gt_bin, spacing)
        rec[f"{k}_assd"] = assd_mm(pred, gt_bin, spacing)
    rec["status"] = "ok"
    return rec


FIELDS = ["case_id", "dataset", "organ", "slot", "status", "exception", "scored_at", "label_path"]
for _k in MASKS:
    FIELDS += [f"{_k}_dice", f"{_k}_hd95", f"{_k}_assd"]


def _num(v):
    if v is None or v == "" or v == "None":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x:
        return None
    return x


def write_outputs(rows):
    EVAL.mkdir(parents=True, exist_ok=True)
    csv_p = EVAL / "per_case_dice_hd95_assd.csv"
    with csv_p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: x.get("case_id") or ""):
            out = dict(r)
            if isinstance(out.get("spacing_zyx"), (list, tuple)):
                out["spacing_zyx"] = json.dumps(out["spacing_zyx"])
            w.writerow(out)
    ok = [r for r in rows if r.get("status") == "ok"]
    means = {"n_ok": len(ok), "n_total": len(rows), "updated": now()}
    for k in MASKS:
        for metric in ("dice", "hd95", "assd"):
            col = f"{k}_{metric}"
            vals = []
            for r in ok:
                x = _num(r.get(col))
                if x is not None:
                    vals.append(x)
            means[col] = float(sum(vals) / len(vals)) if vals else None
            means[f"{col}_n"] = len(vals)
    (EVAL / "means.json").write_text(json.dumps(means, indent=2) + "\n")
    return csv_p, means


def discovered_cases():
    out = []
    croot = OUT / "cases"
    if not croot.is_dir():
        return out
    for d in sorted(croot.iterdir()):
        if not d.is_dir():
            continue
        if (d / "score.json").is_file() and list(d.glob("*_ge14.npz")):
            try:
                sc = json.loads((d / "score.json").read_text())
            except Exception:
                continue
            if sc.get("status") == "ok" and sc.get("ge1_dice") is not None:
                out.append(d.name)
    return out


def load_done():
    p = EVAL / "per_case_dice_hd95_assd.csv"
    done = {}
    if p.is_file():
        with p.open() as f:
            for row in csv.DictReader(f):
                if row.get("status") == "ok" and _num(row.get("sax2d_hd95")) is not None:
                    done[row["case_id"]] = row
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()
    EVAL.mkdir(parents=True, exist_ok=True)
    (EXP / "logs").mkdir(parents=True, exist_ok=True)
    (EXP / "logs" / "hdassd.pid").write_text(str(os.getpid()) + "\n")
    print(f"[hdassd] start workers={args.workers} watch={args.watch} at={now()}", flush=True)

    known = load_done()
    while True:
        cases = discovered_cases()
        todo = [c for c in cases if c not in known]
        if todo:
            print(f"[hdassd] todo={len(todo)} done={len(known)} discovered={len(cases)} at={now()}", flush=True)
            with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = {ex.submit(score_one, cid): cid for cid in todo}
                for fut in as_completed(futs):
                    cid = futs[fut]
                    try:
                        rec = fut.result()
                    except Exception:
                        rec = {"case_id": cid, "status": "failed", "exception": traceback.format_exc(),
                               "scored_at": now()}
                    known[cid] = rec
                    if rec.get("status") == "ok":
                        print(f"[hdassd] ok {cid} ge2_dice={rec.get('ge2_dice')} ge2_hd95={rec.get('ge2_hd95')}", flush=True)
                    else:
                        print(f"[hdassd] FAIL {cid} {rec.get('exception')}", flush=True)
            rows = [r for r in known.values() if isinstance(r, dict)]
            csv_p, means = write_outputs(rows)
            print(f"[hdassd] wrote {csv_p} n_ok={means['n_ok']} ge1_dice={means.get('ge1_dice')} ge2_dice={means.get('ge2_dice')}", flush=True)
        if not args.watch:
            break
        fleet_done = False
        st = EXP / "STATUS.json"
        if st.is_file():
            try:
                s = json.loads(st.read_text())
                fleet_done = s.get("pending_jobs") == 0 and s.get("n_running") == 0
            except Exception:
                fleet_done = False
        if fleet_done:
            cases2 = discovered_cases()
            todo2 = [c for c in cases2 if c not in known]
            if not todo2:
                print(f"[hdassd] ALL_DONE n={len(known)} at={now()}", flush=True)
                break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
