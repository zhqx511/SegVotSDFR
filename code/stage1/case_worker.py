#!/usr/bin/env python3
"""Stage I case worker: four-model inference, restricted TTA, and nested voting.

Runs SAX2D, SAX3D, LAX2D and LAX3D for one abdominal case, or for one MM-WHS
volume, and writes the nested vote masks ge1, ge2, ge3 and ge4
(VoteUnion, Vote2, Vote3+ and Vote4).

CUDA_VISIBLE_DEVICES must already be set to the physical GPU by the scheduler;
this process always uses logical cuda:0. Existing model packs and
checkpoint_final files are not overwritten.
Missing or empty TotalSeg skips the case (empty_window / failed) and never
falls back to a ground-truth ROI.
Missing weights skip the case and never borrow another method, organ, or donor.
"""
from __future__ import annotations

# Paper mapping: Stage I - Sec. 3.3 four-model (SAX2D/SAX3D/LAX2D/LAX3D) inference with restricted TTA and nested votes (3.3.2: ge1=VoteUnion, ge2=Vote2, ge3=Vote3+, ge4=Vote4). Upstream file: code/stage1/t227u_case_worker.py.
import argparse, csv, fcntl, json, os, sys, time, traceback
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.ndimage import binary_dilation

FM_HELPERS = Path(__file__).resolve().parent
sys.path.insert(0, str(FM_HELPERS))
from tta import (
    adapt_v2, adapt_v2_2d, load_predictor, pad_cdhw_to_patch,
    predict_simple, preprocess_case, roi_from_direct_mask, volume_gate_v2,
)

PKG = Path(__file__).resolve().parents[2]
# Stage I output root. Default <repo>/outputs/stage1_new_mbz3_with_tta; override with SEGVOT_STAGE1_OUT.
ROOT = Path(os.environ["SEGVOT_STAGE1_OUT"]) if os.environ.get("SEGVOT_STAGE1_OUT") else PKG / "outputs/stage1_new_mbz3_with_tta"
PACK_ROOT = PKG / "inputs/packs_parent"
# nnUNet weights root. Default <repo>/weights; override with SEGVOT_WEIGHTS_ROOT.
WEIGHTS = Path(os.environ["SEGVOT_WEIGHTS_ROOT"]) if os.environ.get("SEGVOT_WEIGHTS_ROOT") else PKG / "weights"
RESULTS = WEIGHTS / "data/t391_cascade/nnUNet_results"
RAW = WEIGHTS / "nnUNet_raw_placeholder"
REF = PKG / "inputs/lists/per_case_nonbladder_882.csv"

def _raw_root() -> Path:
    env = os.environ.get("REPRO_RAW_ROOT") or os.environ.get("SEGVOT_RAW_ROOT") or ""
    return Path(env) if env else (PKG / "data")

LITS = _raw_root() / "LiTS/Task03_Liver"
AM = _raw_root() / "AMOS22"
MMWHS = _raw_root() / "MM-WHS"
TS_LITS = PKG / "inputs/totalseg_cache/lits_abd"
TS_AMOS = PKG / "inputs/totalseg_cache/amos_abd"
TS_MM = PKG / "inputs/totalseg_cache/mmwhs_heart"
MAP = PKG / "inputs/lists/MMWHS_CASE_ID_MAP.csv"

TRAINER = "nnUNetTrainerDA5_250epochs"
C2 = dict(arm="IN_affine", lr=1e-4, steps=100, lam_cons=0.5)
GATE = dict(vol_lo=0.50, vol_hi=1.50, iou_min=0.30)
DILATE, PAD = 4, 16
AXES = {
    "lax_cor": {"perm": (1, 0, 2), "inv": (1, 0, 2), "spacing": lambda sx, sy, sz: (sx, sz, sy)},
    "lax_sag": {"perm": (2, 1, 0), "inv": (2, 1, 0), "spacing": lambda sx, sy, sz: (sz, sy, sx)},
}
AX_SEED = {"lax_cor": 17, "lax_sag": 29}
AMOS_GT = {"liver": 6, "spleen": 1, "rkidney": 2}
AMOS_TS = {"liver": "liver.nii.gz", "spleen": "spleen.nii.gz", "rkidney": "kidney_right.nii.gz"}
LABEL_LVM, LABEL_LV, LABEL_RV = 205, 500, 600
NN_RV, NN_LVM, NN_LV = 1, 2, 3
ORGAN_MAP = {"LV": (LABEL_LV, NN_LV), "LVM": (LABEL_LVM, NN_LVM), "RV": (LABEL_RV, NN_RV)}

# Training-image cube sides (not a blanket 480). MM-WHS Dataset402 is a
# permuted GT crop, not a cube — infer permutes only, no resample.
LAX_SIDE = {
    "liver_8": 480,
    "liver_28": 384,
    "amos_0086_liver": 288,
    "amos_0086_spleen": 160,
    "amos_0086_rkidney": 128,
    "amos_0396_liver": 384,
    "amos_0396_spleen": 224,
    "amos_0396_rkidney": 160,
    "amos_0595_liver": 192,
    "mmwhs": None,
}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())


def dice(p, g):
    p = np.asarray(p, bool)
    g = np.asarray(g, bool)
    if g.sum() == 0:
        return float("nan")
    inter = int(np.logical_and(p, g).sum())
    return 2.0 * inter / max(int(p.sum() + g.sum()), 1)


def bbox_pad(mask, pad, shape):
    zz, yy, xx = np.where(mask)
    if zz.size == 0:
        raise RuntimeError("empty_window")
    z0 = max(0, int(zz.min()) - pad)
    y0 = max(0, int(yy.min()) - pad)
    x0 = max(0, int(xx.min()) - pad)
    z1 = min(shape[0] - 1, int(zz.max()) + pad)
    y1 = min(shape[1] - 1, int(yy.max()) + pad)
    x1 = min(shape[2] - 1, int(xx.max()) + pad)
    return z0, y0, x0, z1, y1, x1


def crop_image(img, box):
    z0, y0, x0, z1, y1, x1 = box
    arr = sitk.GetArrayFromImage(img)
    crop = arr[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
    out = sitk.GetImageFromArray(crop.astype(arr.dtype))
    out.SetOrigin(img.TransformIndexToPhysicalPoint((int(x0), int(y0), int(z0))))
    out.SetSpacing(img.GetSpacing())
    out.SetDirection(img.GetDirection())
    return out


def paste_bin(crop_bin, box, shape):
    out = np.zeros(shape, dtype=bool)
    z0, y0, x0, z1, y1, x1 = box
    out[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1] = crop_bin.astype(bool)
    return out


def paste_mc(crop_seg, box, full_shape):
    z0, y0, x0, z1, y1, x1 = box
    out = np.zeros(full_shape, dtype=np.uint8)
    c = np.asarray(crop_seg)
    if c.ndim == 4:
        c = c[0]
    dz, dy, dx = z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1
    c = c[:dz, :dy, :dx]
    out[z0:z0 + c.shape[0], y0:y0 + c.shape[1], x0:x0 + c.shape[2]] = c.astype(np.uint8)
    return out


def vote_ge(masks):
    stacked = np.stack([m.astype(np.uint8) for m in masks], 0)
    vote_k = stacked.sum(0)
    return {k: (vote_k >= k) for k in (1, 2, 3, 4)}, vote_k


def dilate_r(mask, r):
    if r <= 0:
        return mask.astype(bool)
    return binary_dilation(mask.astype(bool), iterations=r)


def classwise_merge_bin(tta, direct):
    ok, ratio, iou = volume_gate_v2(tta > 0, direct > 0, GATE["vol_lo"], GATE["vol_hi"], GATE["iou_min"])
    info = {"ok": bool(ok), "vol_ratio": float(ratio), "iou": float(iou), "use": "tta" if ok else "direct"}
    return ((tta > 0) if ok else (direct > 0)).astype(np.uint8), info


def classwise_merge_mc(tta, direct):
    info = {}
    chosen = {}
    union_ok, uratio, uiou = volume_gate_v2(tta > 0, direct > 0, GATE["vol_lo"], GATE["vol_hi"], GATE["iou_min"])
    info["union"] = {"ok": bool(union_ok), "vol_ratio": float(uratio), "iou": float(uiou)}
    for name, cid in (("rv", NN_RV), ("lvm", NN_LVM), ("lv", NN_LV)):
        ok, ratio, iou = volume_gate_v2(tta == cid, direct == cid, GATE["vol_lo"], GATE["vol_hi"], GATE["iou_min"])
        info[name] = {"ok": bool(ok), "vol_ratio": float(ratio), "iou": float(iou), "use": "tta" if ok else "direct"}
        chosen[cid] = (tta == cid) if ok else (direct == cid)
    out = np.zeros(tta.shape, dtype=np.uint8)
    for cid in (NN_LVM, NN_RV, NN_LV):
        out[chosen[cid]] = cid
    if not union_ok:
        return direct.astype(np.uint8), info
    return out, info


def sitk_from_array(arr, spacing_xyz):
    img = sitk.GetImageFromArray(np.asarray(arr))
    img.SetSpacing(tuple(float(x) for x in spacing_xyz))
    return img


def cube_reference(src, side):
    phys = [float(src.GetSize()[i]) * float(src.GetSpacing()[i]) for i in range(3)]
    ref = sitk.Image([side, side, side], sitk.sitkFloat32)
    ref.SetSpacing(tuple(p / side for p in phys))
    ref.SetOrigin(src.GetOrigin())
    ref.SetDirection(src.GetDirection())
    return ref


def resample_image(src, ref):
    out = sitk.Resample(sitk.Cast(src, sitk.sitkFloat32), ref, sitk.Transform(), sitk.sitkBSpline, 0.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(out).astype(np.float32)


def resample_label_back(lab_zyx, cube_img, crop_img):
    moving = sitk.GetImageFromArray(np.asarray(lab_zyx).astype(np.uint8))
    moving.CopyInformation(cube_img)
    out = sitk.Resample(moving, crop_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(out)


def pred_roi(mask, shape):
    if not np.asarray(mask).any():
        raise RuntimeError("empty_sax_pred_no_fallback")
    hd = binary_dilation(np.asarray(mask, bool), iterations=DILATE)
    box = bbox_pad(hd, PAD, shape)
    return hd, box


def run_arm_on_vol(predictor, img_p, out_dir, kind, seed, device, multiclass=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    orig = {k: v.detach().cpu().clone() for k, v in predictor.network.state_dict().items()}
    predictor.network.load_state_dict(orig, strict=True)
    predictor.list_of_parameters = [orig]
    predictor.use_mirroring = True
    d_m = predict_simple(predictor, img_p, out_dir / "direct_mirror.nii.gz")
    predictor.use_mirroring = False
    d_nm = predict_simple(predictor, img_p, out_dir / "direct_nomirror.nii.gz")
    data_cdhw, _, _ = preprocess_case(predictor, img_p)
    patch = tuple(int(x) for x in predictor.configuration_manager.patch_size)
    roi = roi_from_direct_mask((d_nm > 0).astype(np.uint8), tuple(int(x) for x in data_cdhw.shape[-3:]), dilate=12)
    if kind == "3d":
        data_cdhw, roi, _ = pad_cdhw_to_patch(data_cdhw, roi, patch)
        adapt_v2(predictor.network, data_cdhw, roi, arm=C2["arm"], lr=C2["lr"], steps=C2["steps"],
                 lam_cons=C2["lam_cons"], device=device, seed=seed, patch_size=patch)
    else:
        adapt_v2_2d(predictor.network, data_cdhw, roi, arm=C2["arm"], lr=C2["lr"], steps=C2["steps"],
                    lam_cons=C2["lam_cons"], device=device, seed=seed, patch_hw=patch[-2:])
    predictor.use_mirroring = True
    tta = predict_simple(predictor, img_p, out_dir / "tta_mirror.nii.gz")
    if multiclass:
        gated, info = classwise_merge_mc(tta, d_m)
    else:
        gated, info = classwise_merge_bin(tta, d_m)
    predictor.network.load_state_dict(orig, strict=True)
    return gated, info


def load_ref_row(case_id):
    with REF.open() as f:
        for r in csv.DictReader(f):
            if r["case_id"] == case_id:
                out = dict(r)
                for k in ("ge1_dice", "ge2_dice", "ge3_dice", "ge4_dice",
                          "lax2d_dice", "lax3d_dice", "locator_dice", "teacher_dice"):
                    if r.get(k) not in (None, ""):
                        try:
                            out[k] = float(r[k])
                        except ValueError:
                            pass
                return out
    raise KeyError(case_id)


def load_all_ref():
    with REF.open() as f:
        return list(csv.DictReader(f))


def load_mmwhs_map():
    rows = list(csv.DictReader(MAP.open()))
    by_csv = {r["csv_case_id"]: r for r in rows}
    by_vol = {}
    for r in rows:
        by_vol.setdefault(r["mmwhs_case"], []).append(r)
    return by_csv, by_vol


def load_pack(method):
    p = PACK_ROOT / method / "pack.json"
    if not p.is_file():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def slot_for(row):
    ds, organ, proto, cid = row["dataset"], row["organ"], row.get("protocol") or "", row["case_id"]
    if ds == "MM-WHS":
        return "mmwhs"
    if ds == "LiTS":
        n = int(cid.split("_")[-1])
        if n == 8 or (0 <= n <= 27):
            return "liver_8"
        if 29 <= n <= 130:
            return "liver_28"
        raise KeyError(f"lits_id_unmapped:{n}")
    if ds == "AMOS_CT":
        organ = organ or cid.split("_")[3]
        if organ == "kidney_right":
            organ = "rkidney"
        if proto == "ct512":
            return f"amos_0086_{organ}"
        if proto == "ct768":
            return f"amos_0396_{organ}"
        raise KeyError(f"amos_ct_protocol_unmapped:{proto}")
    if ds == "AMOS_MRI":
        return "amos_0595_liver"
    raise KeyError(f"dataset_unmapped:{ds}")


def _remap_weight_path(p):
    """Map a checkpoint/model path recorded in pack.json to the local weights root.

    pack.json stores absolute paths of the upstream package, e.g.
    <upstream>/weights/data/t391_cascade/.../checkpoint_final.pth. The part after
    the last '/weights/' is kept and re-rooted at WEIGHTS. Paths without a
    '/weights/' segment are returned unchanged. Only path resolution changes;
    the selected checkpoint per slot/arm is the same.
    """
    if not p:
        return p
    s = str(p)
    marker = "/weights/"
    if marker in s:
        return str(WEIGHTS / s.rsplit(marker, 1)[1])
    return s


def finals_for(pack, slot):
    arms = (pack.get("arms") or {}).get(slot) or {}
    out = {}
    missing = []
    for arm in ("sax2d", "sax3d", "lax2d", "lax3d"):
        rec = arms.get(arm) or {}
        ck = _remap_weight_path(rec.get("checkpoint_final"))
        p = Path(ck) if ck else None
        exists = bool(p) and p.is_file() and p.stat().st_size > 0
        out[arm] = {
            "path": ck,
            "exists": exists,
            "dataset": rec.get("dataset"),
            "cfg": rec.get("cfg"),
            "model_dir": _remap_weight_path(rec.get("path")),
        }
        if not exists:
            missing.append(f"{slot}/{arm}")
    return out, missing


def model_dir_from(finals, arm):
    rec = finals[arm]
    if rec.get("model_dir"):
        return Path(rec["model_dir"])
    ds = rec["dataset"]
    # dataset id may be int
    cfg = rec["cfg"]
    # discover under RESULTS
    hits = list(RESULTS.glob(f"Dataset{int(ds):03d}_*/{TRAINER}__nnUNetPlans__{cfg}"))
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"model_dir {arm} ds={ds} cfg={cfg}")


def find_lits(n):
    for sub in ("imagesTr", "imagesTs"):
        img = LITS / sub / f"liver_{n}.nii.gz"
        if img.is_file():
            lab = LITS / sub.replace("images", "labels") / f"liver_{n}.nii.gz"
            return img, lab
    return None, None


def find_amos(n):
    for sub in ("imagesTr", "imagesVa", "imagesTs"):
        img = AM / sub / f"amos_{n:04d}.nii.gz"
        if img.is_file():
            lab = AM / sub.replace("images", "labels") / f"amos_{n:04d}.nii.gz"
            return img, lab
    return None, None


def ts_and_data(row, mmap_csv=None):
    ds, cid = row["dataset"], row["case_id"]
    if ds == "LiTS":
        n = int(cid.split("_")[-1])
        img, lab = find_lits(n)
        ts = TS_LITS / f"lits_{n}" / "liver.nii.gz"
        return dict(img=img, lab=lab, ts=ts, gt_mode="lits_liver1", original=f"liver_{n}", seed=n)
    if ds in ("AMOS_CT", "AMOS_MRI"):
        n = int(cid.split("_")[2])
        organ = row["organ"] if ds == "AMOS_CT" else "liver"
        if organ == "kidney_right":
            organ = "rkidney"
        img, lab = find_amos(n)
        ts = TS_AMOS / f"amos_{n:04d}" / AMOS_TS[organ]
        return dict(img=img, lab=lab, ts=ts, gt_mode="amos", gt_id=AMOS_GT[organ], organ=organ,
                    original=f"amos_{n:04d}", seed=n)
    if ds == "MM-WHS":
        m = (mmap_csv or {})[cid]
        original = m["mmwhs_case"]  # mr_train_1001
        tid = int(original.split("_")[-1])
        img = MMWHS / f"{original}_image.nii.gz"
        lab = MMWHS / f"{original}_label.nii.gz"
        ts = TS_MM / f"{original}_heart.nii.gz"
        return dict(img=img, lab=lab, ts=ts, gt_mode="mmwhs", original=original, seed=tid,
                    organ=row["organ"], mmwhs_map=m)
    raise KeyError(ds)


def read_ts_or_skip(ts_path, shape):
    if ts_path is None or not Path(ts_path).is_file():
        return None, "missing_totalseg"
    ts = sitk.GetArrayFromImage(sitk.ReadImage(str(ts_path))) > 0
    if shape is not None and tuple(ts.shape) != tuple(shape):
        return None, f"ts_shape_mismatch:{tuple(ts.shape)}!={tuple(shape)}"
    if int(ts.sum()) == 0:
        return None, "empty_window"
    return ts, None


def gt_bin_from(lab_img, meta, organ=None):
    gt = sitk.GetArrayFromImage(lab_img) if not isinstance(lab_img, np.ndarray) else lab_img
    mode = meta["gt_mode"]
    if mode == "lits_liver1":
        return gt == 1
    if mode == "amos":
        return gt == int(meta["gt_id"])
    if mode == "mmwhs":
        raw_id, _ = ORGAN_MAP[organ]
        return gt == raw_id
    raise KeyError(mode)


def atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def is_valid_score(path: Path):
    if not path.is_file() or path.stat().st_size < 40:
        return False
    try:
        d = json.loads(path.read_text())
    except Exception:
        return False
    if d.get("status") in ("oom",):
        return False
    if d.get("status") in ("skipped", "empty_window", "failed", "missing_totalseg", "missing_weights", "missing_data"):
        return True
    return all(k in d and d[k] is not None for k in ("ge1_dice", "ge2_dice", "ge3_dice", "ge4_dice"))


def append_csv(method, rec):
    csv_p = ROOT / method / "results.csv"
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "finished_at", "case_id", "method", "status", "slot", "dataset", "organ", "protocol",
        "original", "lax_side", "ge1_dice", "ge2_dice", "ge3_dice", "ge4_dice",
        "sax2d_dice", "sax3d_dice", "lax2d_dice", "lax3d_dice",
        "elapsed_s", "ts_path", "reason", "physical_gpu",
    ]
    row = {k: rec.get(k, "") for k in fields}
    line = ",".join(json.dumps(row[k] if not isinstance(row[k], str) else row[k], default=str) if k.endswith("dice") or k in ("elapsed_s",) else str(row[k]).replace(",", ";") for k in fields)
    # simpler csv writer with lock
    lock_p = ROOT / method / "results.csv.lock"
    with lock_p.open("a+") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        new = not csv_p.is_file() or csv_p.stat().st_size == 0
        with csv_p.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)
        man = ROOT / method / "manifest.jsonl"
        with man.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def write_skip(method, case_id, reason, extra=None):
    case_dir = ROOT / method / "cases" / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "case_id": case_id,
        "method": method,
        "status": reason if reason in ("empty_window", "missing_totalseg", "missing_weights", "missing_data", "failed", "skipped") else "failed",
        "reason": reason,
        "no_gt_roi_fallback": True,
        "finished_at": now(),
        "ge1_dice": None, "ge2_dice": None, "ge3_dice": None, "ge4_dice": None,
    }
    if extra:
        rec.update(extra)
    atomic_write_json(case_dir / "score.json", rec)
    append_csv(method, rec)
    print(json.dumps({"skip": case_id, "method": method, "reason": reason}), flush=True)
    return rec


def score_bundle(gt_bin, tickets, ref=None):
    bins = [tickets[a] for a in ("sax2d", "sax3d", "lax2d", "lax3d")]
    ge, vote_k = vote_ge(bins)
    free = dilate_r(ge[1] & ~ge[4], 3)
    rec = {
        "ge1_dice": dice(ge[1], gt_bin),
        "ge2_dice": dice(ge[2], gt_bin),
        "ge3_dice": dice(ge[3], gt_bin),
        "ge4_dice": dice(ge[4], gt_bin),
        "sax2d_dice": dice(bins[0], gt_bin),
        "sax3d_dice": dice(bins[1], gt_bin),
        "lax2d_dice": dice(bins[2], gt_bin),
        "lax3d_dice": dice(bins[3], gt_bin),
        "core_vox": int(ge[4].sum()),
        "free_vox": int(free.sum()),
        "vote_hist": {str(k): int((vote_k == k).sum()) for k in range(5)},
        "gt_vox": int(gt_bin.sum()),
    }
    if ref:
        deltas = {}
        fail = False
        for k in ("ge1_dice", "ge2_dice", "ge3_dice", "ge4_dice"):
            if k in ref and ref[k] is not None:
                d = float(rec[k]) - float(ref[k])
                deltas[k] = d
                deltas[k + "_ref"] = float(ref[k])
                deltas[k + "_abs"] = abs(d)
                if abs(d) > 0.05:
                    fail = True
        rec["deltas"] = deltas
        rec["gate"] = "FAIL" if fail else "PASS"
        rec["ref"] = {k: ref.get(k) for k in ("ge1_dice", "ge2_dice", "ge3_dice", "ge4_dice",
                                              "lax2d_dice", "lax3d_dice", "locator_dice", "teacher_dice")}
    return rec, bins, ge, vote_k, free


def save_npz(path, bins, ge, vote_k, free):
    np.savez_compressed(
        path,
        ge1=ge[1], ge2=ge[2], ge3=ge[3], ge4=ge[4],
        vote_k=vote_k, free=free.astype(np.uint8),
        sax2d=bins[0], sax3d=bins[1], lax2d=bins[2], lax3d=bins[3],
    )


def run_lax_binary(preds, crop_img, case_dir, lax_side, seed, device, hd, box, shape, tickets, prefix=""):
    crop_arr = sitk.GetArrayFromImage(crop_img)
    sx, sy, sz = [float(x) for x in crop_img.GetSpacing()]
    for arm, kind in (("lax2d", "2d"), ("lax3d", "3d")):
        votes = []
        for ax, spec in AXES.items():
            adir = case_dir / f"{prefix}{arm}_{ax}"
            adir.mkdir(parents=True, exist_ok=True)
            perm = np.transpose(crop_arr, spec["perm"])
            spacing = spec["spacing"](sx, sy, sz)
            src = sitk_from_array(perm.astype(np.float32), spacing)
            if lax_side:
                ref = cube_reference(src, lax_side)
                cube = resample_image(src, ref)
                cube_img = sitk.GetImageFromArray(cube)
                cube_img.CopyInformation(ref)
                cube_img.SetSpacing((1.0, 1.0, 1.0))
                cp = adir / "crop_0000.nii.gz"
                sitk.WriteImage(cube_img, str(cp))
                print(f"[{arm}_{ax}] start side={lax_side}", flush=True)
                gated, info = run_arm_on_vol(preds[arm], cp, adir, kind, seed=seed + AX_SEED[ax], device=device)
                cube_geom = sitk.GetImageFromArray((gated > 0).astype(np.uint8))
                cube_geom.CopyInformation(ref)
                back_on_perm = resample_label_back((gated > 0).astype(np.uint8), cube_geom, src)
                back = np.transpose(back_on_perm > 0, spec["inv"])
            else:
                cp = adir / "crop_0000.nii.gz"
                sitk.WriteImage(src, str(cp))
                print(f"[{arm}_{ax}] start permute_only", flush=True)
                gated, info = run_arm_on_vol(preds[arm], cp, adir, kind, seed=seed + AX_SEED[ax], device=device)
                back = np.transpose(np.asarray(gated) > 0, spec["inv"])
            votes.append(back)
            (adir / "gate.json").write_text(json.dumps(info, indent=1))
            print(f"[{arm}_{ax}] done use={info.get('use')}", flush=True)
        merged = np.zeros_like(votes[0], dtype=bool)
        for v in votes:
            merged |= np.asarray(v).astype(bool)
        full = paste_bin(merged, box, shape)
        full &= hd
        tickets[arm] = full
        print(f"[{arm}] vox={int(full.sum())}", flush=True)


def run_lax_mc(preds, crop_img, case_dir, seed, device, hd, box, shape, tickets):
    crop_arr = sitk.GetArrayFromImage(crop_img)
    sx, sy, sz = [float(x) for x in crop_img.GetSpacing()]
    for arm, kind in (("lax2d", "2d"), ("lax3d", "3d")):
        votes = []
        for ax, spec in AXES.items():
            adir = case_dir / f"{arm}_{ax}"
            adir.mkdir(parents=True, exist_ok=True)
            perm = np.transpose(crop_arr, spec["perm"])
            spacing = spec["spacing"](sx, sy, sz)
            src = sitk_from_array(perm.astype(np.float32), spacing)
            cp = adir / "crop_0000.nii.gz"
            sitk.WriteImage(src, str(cp))
            print(f"[{arm}_{ax}] start permute_only_mc", flush=True)
            gated, info = run_arm_on_vol(preds[arm], cp, adir, kind, seed=seed + AX_SEED[ax], device=device, multiclass=True)
            back = np.transpose(np.asarray(gated), spec["inv"])
            votes.append(back)
            (adir / "gate.json").write_text(json.dumps(info, indent=1))
            print(f"[{arm}_{ax}] done", flush=True)
        merged = np.zeros_like(votes[0], dtype=np.uint8)
        for v in votes:
            for cid in (NN_RV, NN_LVM, NN_LV):
                merged[v == cid] = cid
        full = paste_mc(merged, box, shape)
        full[~hd] = 0
        tickets[arm] = full
        print(f"[{arm}] fg={int((full > 0).sum())}", flush=True)


def setup_nnunet_env():
    os.environ.setdefault("nnUNet_raw", str(RAW))
    os.environ.setdefault("nnUNet_preprocessed", str(WEIGHTS / "nnUNet_preprocessed_placeholder"))
    os.environ.setdefault("nnUNet_results", str(RESULTS))
    os.environ.setdefault("nnUNet_compile", "false")


def load_preds(finals, device):
    preds = {}
    for arm in ("sax2d", "sax3d", "lax2d", "lax3d"):
        md = Path(finals[arm]["model_dir"])
        ck = md / "fold_0" / "checkpoint_final.pth"
        if not ck.is_file():
            raise FileNotFoundError(ck)
        print(f"[final] {arm} {ck}", flush=True)
        preds[arm] = load_predictor(md, device)
    return preds


def run_binary_case(method, row, pack, device, physical_gpu):
    case_id = row["case_id"]
    slot = slot_for(row)
    case_dir = ROOT / method / "cases" / case_id
    score_p = case_dir / "score.json"
    if is_valid_score(score_p):
        print(json.dumps({"skip_resume": case_id, "method": method}), flush=True)
        return {"case_id": case_id, "status": "already_done"}

    finals, missing = finals_for(pack, slot)
    if missing:
        return write_skip(method, case_id, "missing_weights", {"slot": slot, "missing": missing})

    meta = ts_and_data(row)
    if meta["img"] is None or not meta["img"].is_file() or meta["lab"] is None or not meta["lab"].is_file():
        return write_skip(method, case_id, "missing_data", {
            "img": str(meta["img"]) if meta["img"] else None,
            "lab": str(meta["lab"]) if meta["lab"] else None,
            "slot": slot,
        })

    case_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    img = sitk.ReadImage(str(meta["img"]))
    lab = sitk.ReadImage(str(meta["lab"]))
    gt_bin = gt_bin_from(lab, meta)
    shape = gt_bin.shape
    ts, ts_reason = read_ts_or_skip(meta["ts"], shape)
    if ts is None:
        return write_skip(method, case_id, ts_reason, {"ts_path": str(meta["ts"]), "slot": slot})

    lax_side = LAX_SIDE[slot]
    print(f"[{method} {case_id}] slot={slot} lax_side={lax_side} shape={shape} gpu={physical_gpu}", flush=True)

    preds = load_preds(finals, device)
    hd_ts = binary_dilation(ts, iterations=DILATE)
    box_ts = bbox_pad(hd_ts, PAD, shape)
    crop_ts = crop_image(img, box_ts)
    crop_ts_p = case_dir / "crop_ts_0000.nii.gz"
    sitk.WriteImage(crop_ts, str(crop_ts_p))

    infer_meta = {
        "method": method,
        "case_id": case_id,
        "slot": slot,
        "no_gt_roi_fallback": True,
        "ts_path": str(meta["ts"]),
        "lax_side": lax_side,
        "box_ts": list(box_ts),
        "crop_ts_shape": list(sitk.GetArrayFromImage(crop_ts).shape),
        "started_at": now(),
        "physical_gpu": physical_gpu,
    }

    tickets = {}
    seed = int(meta["seed"])

    if method in ("new_mbz2", "new_mbz3"):
        infer_meta["window"] = {
            "sax2d": "TS_dilate4_pad16",
            "sax3d": "TS_dilate4_pad16",
            "lax": f"TS_dilate4_pad16_permute_cube{lax_side}",
        }
        print(f"[sax2d] TS ROI box={box_ts}", flush=True)
        sax2d_g, sax2d_info = run_arm_on_vol(preds["sax2d"], crop_ts_p, case_dir / "sax2d", "2d", seed=seed, device=device)
        sax2d_full = paste_bin(sax2d_g > 0, box_ts, shape) & hd_ts
        tickets["sax2d"] = sax2d_full
        (case_dir / "sax2d" / "gate.json").write_text(json.dumps(sax2d_info, indent=1))
        print(f"[sax2d] done use={sax2d_info['use']} dice={dice(sax2d_full, gt_bin):.4f}", flush=True)

        print(f"[sax3d] TS ROI box={box_ts}", flush=True)
        sax3d_g, sax3d_info = run_arm_on_vol(preds["sax3d"], crop_ts_p, case_dir / "sax3d", "3d", seed=seed + 11, device=device)
        sax3d_full = paste_bin(sax3d_g > 0, box_ts, shape) & hd_ts
        tickets["sax3d"] = sax3d_full
        (case_dir / "sax3d" / "gate.json").write_text(json.dumps(sax3d_info, indent=1))
        print(f"[sax3d] done use={sax3d_info['use']} dice={dice(sax3d_full, gt_bin):.4f}", flush=True)

        infer_meta["box_sax3d"] = list(box_ts)
        infer_meta["box_lax"] = list(box_ts)
        atomic_write_json(case_dir / "infer_meta.json", infer_meta)
        print(f"[lax] TS ROI box={box_ts} side={lax_side}", flush=True)
        run_lax_binary(preds, crop_ts, case_dir, lax_side, seed, device, hd_ts, box_ts, shape, tickets)
        boxes = {"box_ts": list(box_ts), "box_sax3d": list(box_ts), "box_lax": list(box_ts)}
        hd_used = hd_ts
    else:
        # new_mbz1: TS→SAX2D; pred ROI→SAX3D; union pred ROI→LAX
        infer_meta["window"] = {
            "sax2d": "TS_dilate4_pad16",
            "sax3d": "SAX2D_pred_dilate4_pad16",
            "lax": "union(SAX2D,SAX3D)_pred_dilate4_pad16",
        }
        print(f"[sax2d] TS ROI box={box_ts}", flush=True)
        sax2d_g, sax2d_info = run_arm_on_vol(preds["sax2d"], crop_ts_p, case_dir / "sax2d", "2d", seed=seed, device=device)
        sax2d_full = paste_bin(sax2d_g > 0, box_ts, shape) & hd_ts
        tickets["sax2d"] = sax2d_full
        (case_dir / "sax2d" / "gate.json").write_text(json.dumps(sax2d_info, indent=1))
        print(f"[sax2d] done use={sax2d_info['use']} dice={dice(sax2d_full, gt_bin):.4f}", flush=True)

        hd_s3, box_s3 = pred_roi(sax2d_full, shape)
        crop_s3 = crop_image(img, box_s3)
        crop_s3_p = case_dir / "sax3d_crop_0000.nii.gz"
        sitk.WriteImage(crop_s3, str(crop_s3_p))
        print(f"[sax3d] pred ROI box={box_s3} crop={sitk.GetArrayFromImage(crop_s3).shape}", flush=True)
        sax3d_g, sax3d_info = run_arm_on_vol(preds["sax3d"], crop_s3_p, case_dir / "sax3d", "3d", seed=seed + 11, device=device)
        sax3d_full = paste_bin(sax3d_g > 0, box_s3, shape) & hd_s3
        tickets["sax3d"] = sax3d_full
        (case_dir / "sax3d" / "gate.json").write_text(json.dumps(sax3d_info, indent=1))
        print(f"[sax3d] done use={sax3d_info['use']} dice={dice(sax3d_full, gt_bin):.4f}", flush=True)

        union = sax2d_full | sax3d_full
        hd_lx, box_lx = pred_roi(union, shape)
        crop_lx = crop_image(img, box_lx)
        infer_meta["box_sax3d"] = list(box_s3)
        infer_meta["box_lax"] = list(box_lx)
        atomic_write_json(case_dir / "infer_meta.json", infer_meta)
        print(f"[lax] union ROI box={box_lx} side={lax_side}", flush=True)
        run_lax_binary(preds, crop_lx, case_dir, lax_side, seed, device, hd_lx, box_lx, shape, tickets)
        boxes = {"box_ts": list(box_ts), "box_sax3d": list(box_s3), "box_lax": list(box_lx)}
        hd_used = hd_lx

    ref = load_ref_row(case_id)
    scored, bins, ge, vote_k, free = score_bundle(gt_bin, tickets, ref=ref)
    elapsed = round(time.time() - t0, 1)
    rec = {
        "case_id": case_id,
        "method": method,
        "scheme": method,
        "status": "ok",
        "dataset": row["dataset"],
        "organ": row["organ"],
        "protocol": row.get("protocol") or "",
        "cohort": row.get("cohort") or "",
        "original": meta["original"],
        "slot": slot,
        "no_gt_roi_fallback": True,
        "ts_path": str(meta["ts"]),
        "lax_side": lax_side,
        "models": {a: finals[a] for a in finals},
        "physical_gpu": physical_gpu,
        "elapsed_s": elapsed,
        "finished_at": now(),
        **boxes,
        **scored,
        "window": infer_meta["window"],
    }
    npz_name = f"{row['organ']}_ge14.npz" if row.get("organ") else "ge14.npz"
    if rec["organ"] == "liver" or row["dataset"] == "LiTS":
        npz_name = "liver_ge14.npz"
    save_npz(case_dir / npz_name, bins, ge, vote_k, free)
    atomic_write_json(score_p, rec)
    append_csv(method, rec)
    print(json.dumps({
        "done": case_id, "method": method, "status": "ok", "gate": rec.get("gate"),
        "ge1": rec["ge1_dice"], "ge4": rec["ge4_dice"], "elapsed_s": elapsed,
    }, default=str), flush=True)
    return rec


def run_mmwhs_volume(method, original, pack, device, physical_gpu, mmap_by_vol, rows_by_id):
    """One volume inference, write three organ score.json under csv case_ids."""
    slot = "mmwhs"
    vol_rows = mmap_by_vol[original]
    csv_ids = [r["csv_case_id"] for r in vol_rows]
    if all(is_valid_score(ROOT / method / "cases" / cid / "score.json") for cid in csv_ids):
        print(json.dumps({"skip_resume_vol": original, "method": method, "ids": csv_ids}), flush=True)
        return {"status": "already_done", "original": original}

    finals, missing = finals_for(pack, slot)
    if missing:
        for cid in csv_ids:
            write_skip(method, cid, "missing_weights", {"slot": slot, "missing": missing, "original": original})
        return {"status": "missing_weights", "original": original}

    tid = int(original.split("_")[-1])
    img_p = MMWHS / f"{original}_image.nii.gz"
    lab_p = MMWHS / f"{original}_label.nii.gz"
    ts_p = TS_MM / f"{original}_heart.nii.gz"
    if not img_p.is_file() or not lab_p.is_file():
        for cid in csv_ids:
            write_skip(method, cid, "missing_data", {"img": str(img_p), "lab": str(lab_p), "original": original})
        return {"status": "missing_data", "original": original}

    vol_dir = ROOT / method / "volumes" / original
    vol_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    img = sitk.ReadImage(str(img_p))
    lab_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(lab_p)))
    shape = lab_arr.shape
    ts, ts_reason = read_ts_or_skip(ts_p, shape)
    if ts is None:
        for cid in csv_ids:
            write_skip(method, cid, ts_reason, {"ts_path": str(ts_p), "original": original, "slot": slot})
        return {"status": ts_reason, "original": original}

    print(f"[{method} {original}] mmwhs heart TS lax=permute_only shape={shape} gpu={physical_gpu}", flush=True)
    preds = load_preds(finals, device)
    hd_ts = binary_dilation(ts, iterations=DILATE)
    box_ts = bbox_pad(hd_ts, PAD, shape)
    crop_ts = crop_image(img, box_ts)
    crop_ts_p = vol_dir / "crop_ts_0000.nii.gz"
    sitk.WriteImage(crop_ts, str(crop_ts_p))
    tickets = {}
    seed = tid

    if method in ("new_mbz2", "new_mbz3"):
        window = {"sax2d": "TS_heart_dilate4_pad16", "sax3d": "TS_heart_dilate4_pad16", "lax": "TS_heart_permute_only"}
        print(f"[sax2d] TS heart box={box_ts}", flush=True)
        g, info = run_arm_on_vol(preds["sax2d"], crop_ts_p, vol_dir / "sax2d", "2d", seed=seed, device=device, multiclass=True)
        full = paste_mc(g, box_ts, shape)
        full[~hd_ts] = 0
        tickets["sax2d"] = full
        (vol_dir / "sax2d" / "gate.json").write_text(json.dumps(info, indent=1))
        g, info = run_arm_on_vol(preds["sax3d"], crop_ts_p, vol_dir / "sax3d", "3d", seed=seed + 11, device=device, multiclass=True)
        full = paste_mc(g, box_ts, shape)
        full[~hd_ts] = 0
        tickets["sax3d"] = full
        (vol_dir / "sax3d" / "gate.json").write_text(json.dumps(info, indent=1))
        run_lax_mc(preds, crop_ts, vol_dir, seed, device, hd_ts, box_ts, shape, tickets)
        boxes = {"box_ts": list(box_ts), "box_sax3d": list(box_ts), "box_lax": list(box_ts)}
        hd_s3 = hd_ts
        hd_lx = hd_ts
    else:
        window = {
            "sax2d": "TS_heart_dilate4_pad16",
            "sax3d": "SAX2D_pred_dilate4_pad16",
            "lax": "union(SAX2D,SAX3D)_pred_dilate4_pad16_permute_only",
        }
        print(f"[sax2d] TS heart box={box_ts}", flush=True)
        g, info = run_arm_on_vol(preds["sax2d"], crop_ts_p, vol_dir / "sax2d", "2d", seed=seed, device=device, multiclass=True)
        full = paste_mc(g, box_ts, shape)
        full[~hd_ts] = 0
        tickets["sax2d"] = full
        (vol_dir / "sax2d" / "gate.json").write_text(json.dumps(info, indent=1))
        hd_s3, box_s3 = pred_roi(full > 0, shape)
        crop_s3 = crop_image(img, box_s3)
        crop_s3_p = vol_dir / "sax3d_crop_0000.nii.gz"
        sitk.WriteImage(crop_s3, str(crop_s3_p))
        g, info = run_arm_on_vol(preds["sax3d"], crop_s3_p, vol_dir / "sax3d", "3d", seed=seed + 11, device=device, multiclass=True)
        full = paste_mc(g, box_s3, shape)
        full[~hd_s3] = 0
        tickets["sax3d"] = full
        (vol_dir / "sax3d" / "gate.json").write_text(json.dumps(info, indent=1))
        union = (tickets["sax2d"] > 0) | (tickets["sax3d"] > 0)
        hd_lx, box_lx = pred_roi(union, shape)
        crop_lx = crop_image(img, box_lx)
        run_lax_mc(preds, crop_lx, vol_dir, seed, device, hd_lx, box_lx, shape, tickets)
        boxes = {"box_ts": list(box_ts), "box_sax3d": list(box_s3), "box_lax": list(box_lx)}

    elapsed = round(time.time() - t0, 1)
    out_rows = []
    for mr in vol_rows:
        cid = mr["csv_case_id"]
        organ = mr["organ"]
        raw_id, nn_id = ORGAN_MAP[organ]
        gt_bin = lab_arr == raw_id
        organ_tickets = {a: (tickets[a] == nn_id) for a in ("sax2d", "sax3d", "lax2d", "lax3d")}
        ref = load_ref_row(cid)
        scored, bins, ge, vote_k, free = score_bundle(gt_bin, organ_tickets, ref=ref)
        case_dir = ROOT / method / "cases" / cid
        case_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "case_id": cid,
            "method": method,
            "scheme": method,
            "status": "ok",
            "dataset": "MM-WHS",
            "organ": organ,
            "protocol": "",
            "original": original,
            "slot": slot,
            "no_gt_roi_fallback": True,
            "ts_path": str(ts_p),
            "lax_side": None,
            "lax_geom": "permute_only_Dataset402",
            "physical_gpu": physical_gpu,
            "elapsed_s": elapsed,
            "finished_at": now(),
            "window": window,
            "volume_shared_infer": True,
            **boxes,
            **scored,
        }
        save_npz(case_dir / f"{organ}_ge14.npz", bins, ge, vote_k, free)
        atomic_write_json(case_dir / "score.json", rec)
        append_csv(method, rec)
        out_rows.append({"case_id": cid, "organ": organ, "gate": rec.get("gate"),
                         "ge1": rec["ge1_dice"], "ge4": rec["ge4_dice"]})
        print(json.dumps({"done": cid, "method": method, "organ": organ, "gate": rec.get("gate"),
                          "ge1": rec["ge1_dice"], "ge4": rec["ge4_dice"], "elapsed_s": elapsed}, default=str), flush=True)
    atomic_write_json(vol_dir / "score.json", {"original": original, "method": method, "organs": out_rows, "elapsed_s": elapsed})
    return {"status": "ok", "original": original, "organs": out_rows, "elapsed_s": elapsed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=("new_mbz3",))
    ap.add_argument("--case-id", default=None, help="CSV case_id for abdomen; for MM-WHS any of the 3 ids is ok if --mmwhs-vol not set")
    ap.add_argument("--mmwhs-vol", default=None, help="mr_train_XXXX, writes 3 organ scores")
    ap.add_argument("--gpu", type=int, default=0, help="logical GPU after CUDA_VISIBLE_DEVICES is set; default 0")
    ap.add_argument("--physical-gpu", type=int, default=None)
    args = ap.parse_args()

    # Never override a watcher-provided CUDA_VISIBLE_DEVICES (would retarget GPU0/1).
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        logical = 0
        physical = args.physical_gpu if args.physical_gpu is not None else args.gpu
    else:
        logical = 0
        vis = os.environ["CUDA_VISIBLE_DEVICES"]
        physical = args.physical_gpu if args.physical_gpu is not None else (int(vis.split(",")[0]) if vis and vis[0].isdigit() else args.gpu)
    if physical not in (0, 1, 2, 3):
        raise SystemExit(f"REFUSE_GPU47 physical={physical} vis={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    setup_nnunet_env()
    device = torch.device(f"cuda:{logical}" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("NO_CUDA")

    pack = load_pack(args.method)
    print(f"[worker] method={args.method} case={args.case_id} vol={args.mmwhs_vol} "
          f"phys={physical} vis={os.environ.get('CUDA_VISIBLE_DEVICES')} device={device} at={now()}", flush=True)

    try:
        if args.mmwhs_vol:
            mmap_csv, mmap_vol = load_mmwhs_map()
            rows_by_id = {r["case_id"]: r for r in load_all_ref()}
            run_mmwhs_volume(args.method, args.mmwhs_vol, pack, device, physical, mmap_vol, rows_by_id)
            return
        rows = {r["case_id"]: r for r in load_all_ref()}
        if args.case_id not in rows:
            raise SystemExit(f"UNKNOWN_CASE {args.case_id}")
        row = rows[args.case_id]
        if row["dataset"] == "MM-WHS":
            mmap_csv, mmap_vol = load_mmwhs_map()
            original = mmap_csv[args.case_id]["mmwhs_case"]
            run_mmwhs_volume(args.method, original, pack, device, physical, mmap_vol, rows)
        else:
            run_binary_case(args.method, row, pack, device, physical)
    except RuntimeError as e:
        msg = str(e)
        if "out of memory" in msg.lower() or "CUDA out of memory" in msg:
            print("OOM", msg, flush=True)
            sys.exit(99)
        if "empty_window" in msg or "empty_sax_pred_no_fallback" in msg:
            if args.mmwhs_vol:
                raise
            write_skip(args.method, args.case_id, "empty_window", {"error": msg})
            return
        traceback.print_exc()
        if args.case_id:
            write_skip(args.method, args.case_id, "failed", {"error": msg})
        sys.exit(2)
    except torch.cuda.OutOfMemoryError as e:
        print("OOM", e, flush=True)
        sys.exit(99)
    except Exception as e:
        traceback.print_exc()
        if args.case_id and not args.mmwhs_vol:
            write_skip(args.method, args.case_id, "failed", {"error": str(e)})
        sys.exit(2)


if __name__ == "__main__":
    main()
