#!/usr/bin/env python3
"""t233u: new_mbz3 14 E2-pack VoteUnion(ge1) / Vote2+(ge2) Dice on the official 882
list, compared with the full four-model (ABCD) votes.

CPU-only re-voting from existing t227u predictions. Does not write under
/data/t411_882/ or official new_mbz2. Does not use GPUs.

Branch letter mapping is the locked t213u / DTEF12 E2 protocol from
dtef12/code/e2_revote_packs.py (also used to build packs under
s2_17_exps_dtef12_20261129 and scored in t213u_20261130):
  A=sax2d, B=sax3d, C=lax2d, D=lax3d.

Vote rule (same file): K = number of included branches; v = sum of those
binary masks; M_j = 1[v >= j] for j=1..4; if j > K, M_j is all False.
ge1 = VoteUnion (v>=1); ge2 = Vote2+ (v>=2). For K=1, ge2 is empty by rule
and dice_ge2 is recorded as null (not scored as 0).

Target GT is evaluation-only, loaded the same way as t227u_hdassd.py.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

OUT_ROOT = Path("/data/zhengquanxin/t233u_new_mbz3_e2packs_ge1ge2_20261202")
EXP = Path("/data/zhengquanxin/work/backup/lunwen/src_fuxian/t227u_new_mbz3_tta882_20261201")
PRED_ROOT = EXP / "out" / "new_mbz3"
SYS_WORKER = EXP / "code"
OFFICIAL_LIST = Path("/root/work/backup/lunwen/per_case_nonbladder_882.csv")
OFFICIAL_LIST_MD5 = "16da48dde1c18a89f19c214ddda94ce2"
OFFICIAL_RESULTS = Path("/data/t411_882/new_mbz2/results.csv")
OFFICIAL_RESULTS_MD5 = "e40e49295dbafc9530750123a79f04c5"

MAPPING_SOURCE = (
    "dtef12/code/e2_revote_packs.py "
    "(t213u E2 Stage I pack builder; packs lived under "
    "s2_17_exps_dtef12_20261129/packs/{tag} and were later scored in "
    "t213u_20261130). Not invented for t233u."
)

BRANCHES = ("sax2d", "sax3d", "lax2d", "lax3d")
NAMED = {
    "A": ("sax2d",),
    "B": ("sax3d",),
    "C": ("lax2d",),
    "D": ("lax3d",),
    "AB": ("sax2d", "sax3d"),
    "AC": ("sax2d", "lax2d"),
    "AD": ("sax2d", "lax3d"),
    "BC": ("sax3d", "lax2d"),
    "BD": ("sax3d", "lax3d"),
    "CD": ("lax2d", "lax3d"),
    "ABC": ("sax2d", "sax3d", "lax2d"),
    "ABD": ("sax2d", "sax3d", "lax3d"),
    "ACD": ("sax2d", "lax2d", "lax3d"),
    "BCD": ("sax3d", "lax2d", "lax3d"),
    "ABCD": ("sax2d", "sax3d", "lax2d", "lax3d"),
}
LABELS = {
    "A": "sax2d-only",
    "B": "sax3d-only",
    "C": "lax2d-only",
    "D": "lax3d-only",
    "AB": "SAX-only",
    "AC": "2D-only",
    "AD": "sax2d+lax3d",
    "BC": "sax3d+lax2d",
    "BD": "3D-only",
    "CD": "LAX-only",
    "ABC": "LOO-lax3d",
    "ABD": "LOO-lax2d",
    "ACD": "LOO-sax3d",
    "BCD": "LOO-sax2d",
    "ABCD": "four-model (full)",
}
PACK_ORDER = [
    "A", "B", "C", "D",
    "AB", "AC", "AD", "BC", "BD", "CD",
    "ABC", "ABD", "ACD", "BCD",
    "ABCD",
]


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dice(p, g):
    p = np.asarray(p, bool)
    g = np.asarray(g, bool)
    if int(g.sum()) == 0:
        return float("nan")
    inter = int(np.logical_and(p, g).sum())
    return 2.0 * inter / max(int(p.sum() + g.sum()), 1)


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


def vote_from(branch_masks, names):
    used = []
    missing = []
    for n in names:
        m = branch_masks.get(n)
        if m is None:
            missing.append(n)
        else:
            used.append((n, np.asarray(m) > 0))
    if missing:
        return None, missing
    acc = None
    for _n, m in used:
        acc = m.astype(np.uint8) if acc is None else acc + m.astype(np.uint8)
    K = len(used)
    ge = {}
    for j in range(1, 5):
        ge[f"ge{j}"] = (acc >= j) if j <= K else np.zeros(acc.shape, dtype=bool)
    return {"vote_k": acc, "K": K, "ge": ge, "used": [n for n, _ in used]}, []


def load_official_ids():
    ids = []
    with OFFICIAL_LIST.open(newline="") as f:
        for row in csv.DictReader(f):
            cid = (row.get("case_id") or "").strip()
            if cid:
                ids.append(cid)
    return ids


def load_gt_bin(case_id: str):
    if str(SYS_WORKER) not in sys.path:
        sys.path.insert(0, str(SYS_WORKER))
    import t227u_case_worker as W
    rows = {r["case_id"]: r for r in W.load_all_ref()}
    if case_id not in rows:
        raise KeyError(f"UNKNOWN_CASE {case_id}")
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
        return gt_bin.astype(bool), spacing, str(lab_p), row
    meta = W.ts_and_data(row)
    lab_img = sitk.ReadImage(str(meta["lab"]))
    gt_bin = W.gt_bin_from(lab_img, meta)
    spacing = spacing_zyx_from_sitk(lab_img)
    return np.asarray(gt_bin).astype(bool), spacing, str(meta["lab"]), row


def score_one(case_id: str):
    rec = {
        "case_id": case_id,
        "status": "ok",
        "exception": None,
        "dataset": None,
        "organ": None,
        "abcd_consistent_ge1": None,
        "abcd_consistent_ge2": None,
        "abcd_consistent_vote_k": None,
        "scorejson_ge1_dice": None,
        "scorejson_ge2_dice": None,
        "recomputed_abcd_ge1_vs_scorejson": None,
        "recomputed_abcd_ge2_vs_scorejson": None,
        "label_path": None,
        "packs": {},
    }
    try:
        case_dir = PRED_ROOT / "cases" / case_id
        if not case_dir.is_dir():
            rec["status"] = "error"
            rec["exception"] = "missing_case_dir"
            return rec
        sc_p = case_dir / "score.json"
        if not sc_p.is_file():
            rec["status"] = "error"
            rec["exception"] = "missing_score_json"
            return rec
        sc = json.loads(sc_p.read_text())
        rec["dataset"] = sc.get("dataset")
        rec["organ"] = sc.get("organ")
        rec["scorejson_ge1_dice"] = sc.get("ge1_dice")
        rec["scorejson_ge2_dice"] = sc.get("ge2_dice")
        if sc.get("status") != "ok":
            rec["status"] = "error"
            rec["exception"] = f"src_status={sc.get('status')}"
            return rec
        gt_bin, spacing, label_path, row = load_gt_bin(case_id)
        rec["label_path"] = label_path
        rec["dataset"] = rec["dataset"] or row.get("dataset")
        rec["organ"] = rec["organ"] or row.get("organ")
        rec["spacing_zyx"] = [float(x) for x in spacing]
        z = np.load(find_npz(case_dir))
        branches = {}
        for k in BRANCHES:
            if k not in z.files:
                rec["status"] = "error"
                rec["exception"] = f"missing_branch_{k}"
                return rec
            branches[k] = np.asarray(z[k]) > 0
        rebuilt, miss = vote_from(branches, BRANCHES)
        if miss:
            rec["status"] = "error"
            rec["exception"] = f"missing_branch:{miss}"
            return rec
        stored_ge1 = np.asarray(z["ge1"]) > 0 if "ge1" in z.files else None
        stored_ge2 = np.asarray(z["ge2"]) > 0 if "ge2" in z.files else None
        rec["abcd_consistent_ge1"] = bool(stored_ge1 is not None and np.array_equal(rebuilt["ge"]["ge1"], stored_ge1))
        rec["abcd_consistent_ge2"] = bool(stored_ge2 is not None and np.array_equal(rebuilt["ge"]["ge2"], stored_ge2))
        if "vote_k" in z.files:
            rec["abcd_consistent_vote_k"] = bool(np.array_equal(rebuilt["vote_k"], np.asarray(z["vote_k"])))
        if tuple(gt_bin.shape) != tuple(rebuilt["vote_k"].shape):
            rec["status"] = "error"
            rec["exception"] = f"shape_mismatch gt={tuple(gt_bin.shape)} pred={tuple(rebuilt['vote_k'].shape)}"
            return rec

        for tag, names in NAMED.items():
            rebuilt_s, miss_s = vote_from(branches, names)
            if miss_s:
                rec["packs"][tag] = {"status": "missing_branch", "missing": miss_s}
                continue
            ge1 = rebuilt_s["ge"]["ge1"]
            ge2 = rebuilt_s["ge"]["ge2"]
            K = rebuilt_s["K"]
            n_ge1 = int(ge1.sum())
            n_ge2 = int(ge2.sum())
            empty_ge1 = n_ge1 == 0
            empty_ge2 = n_ge2 == 0
            d1 = float(dice(ge1, gt_bin))
            # For K<1 should not happen. For K==1, Vote2+ is empty by rule; leave ge2 dice null.
            if K >= 2:
                d2 = float(dice(ge2, gt_bin))
            else:
                d2 = None
            st = "ok"
            if empty_ge1:
                st = "empty_ge1"
            sub = {
                "status": st,
                "K": K,
                "label": LABELS[tag],
                "branches": list(names),
                "dice_ge1": d1,
                "dice_ge2": d2,
                "n_ge1": n_ge1,
                "n_ge2": n_ge2,
                "empty_ge1": empty_ge1,
                "empty_ge2": empty_ge2,
            }
            rec["packs"][tag] = sub

        ab = rec["packs"].get("ABCD") or {}
        if ab.get("status") in ("ok", "empty_ge1") and ab.get("dice_ge1") is not None and rec["scorejson_ge1_dice"] is not None:
            rec["recomputed_abcd_ge1_vs_scorejson"] = float(ab["dice_ge1"]) - float(rec["scorejson_ge1_dice"])
        if ab.get("status") in ("ok", "empty_ge1") and ab.get("dice_ge2") is not None and rec["scorejson_ge2_dice"] is not None:
            rec["recomputed_abcd_ge2_vs_scorejson"] = float(ab["dice_ge2"]) - float(rec["scorejson_ge2_dice"])
        return rec
    except Exception as exc:
        rec["status"] = "error"
        rec["exception"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
        return rec


def _finite(x):
    if x is None:
        return False
    try:
        x = float(x)
    except (TypeError, ValueError):
        return False
    return x == x


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        if x != x:
            return "nan"
        return format(x, ".17g")
    return str(x)


def summarize(rows, official_n, list_md5, results_md5_before, results_md5_after, elapsed_s, workers):
    by_id = {r["case_id"]: r for r in rows}
    n_case_error = sum(1 for r in rows if r.get("status") != "ok")
    n_abcd_mismatch = sum(
        1 for r in rows
        if r.get("status") == "ok" and (
            r.get("abcd_consistent_ge1") is False or r.get("abcd_consistent_ge2") is False
        )
    )
    scorejson_deltas_ge1 = [r.get("recomputed_abcd_ge1_vs_scorejson") for r in rows if _finite(r.get("recomputed_abcd_ge1_vs_scorejson"))]
    scorejson_deltas_ge2 = [r.get("recomputed_abcd_ge2_vs_scorejson") for r in rows if _finite(r.get("recomputed_abcd_ge2_vs_scorejson"))]

    # ABCD reference on its own valid ge1/ge2 cases
    def pack_vals(tag, key, require_ok_not_empty=True):
        xs, ids = [], []
        n_empty, n_err, n_missing = 0, 0, 0
        empty_ids, err_ids = [], []
        for r in rows:
            cid = r["case_id"]
            if r.get("status") != "ok":
                n_err += 1
                err_ids.append({"case_id": cid, "exception": r.get("exception")})
                continue
            sub = (r.get("packs") or {}).get(tag)
            if not sub:
                n_missing += 1
                err_ids.append({"case_id": cid, "exception": "missing_pack_row"})
                continue
            if sub.get("status") == "empty_ge1" and key == "dice_ge1":
                n_empty += 1
                empty_ids.append(cid)
                continue
            if sub.get("status") not in ("ok", "empty_ge1"):
                n_err += 1
                err_ids.append({"case_id": cid, "exception": sub.get("status")})
                continue
            if key == "dice_ge2" and sub.get("K", 0) < 2:
                # definitionally undefined
                continue
            val = sub.get(key)
            if not _finite(val):
                # empty ge2 with K>=2 still has dice 0 if GT nonempty; nan only if empty GT
                if val is None:
                    continue
                continue
            xs.append(float(val))
            ids.append(cid)
        return {
            "values": xs,
            "ids": ids,
            "n": len(xs),
            "n_empty_ge1": n_empty,
            "n_error": n_err,
            "n_missing": n_missing,
            "empty_ge1_ids": empty_ids,
            "error_ids": err_ids,
        }

    packs_out = {}
    abcd_ge1 = pack_vals("ABCD", "dice_ge1")
    abcd_ge2 = pack_vals("ABCD", "dice_ge2")
    abcd_ge1_map = dict(zip(abcd_ge1["ids"], abcd_ge1["values"]))
    abcd_ge2_map = dict(zip(abcd_ge2["ids"], abcd_ge2["values"]))
    abcd_ge1_mean = float(np.mean(abcd_ge1["values"])) if abcd_ge1["values"] else None
    abcd_ge2_mean = float(np.mean(abcd_ge2["values"])) if abcd_ge2["values"] else None

    table_rows = []
    for tag in PACK_ORDER:
        g1 = pack_vals(tag, "dice_ge1")
        g2 = pack_vals(tag, "dice_ge2")
        ge1_mean = float(np.mean(g1["values"])) if g1["values"] else None
        ge2_mean = float(np.mean(g2["values"])) if g2["values"] else None
        # paired deltas on intersection with ABCD valid cases
        pair1_ids = [i for i in g1["ids"] if i in abcd_ge1_map]
        pair2_ids = [i for i in g2["ids"] if i in abcd_ge2_map]
        if pair1_ids:
            p1 = np.asarray([dict(zip(g1["ids"], g1["values"]))[i] for i in pair1_ids], dtype=np.float64)
            a1 = np.asarray([abcd_ge1_map[i] for i in pair1_ids], dtype=np.float64)
            d1 = p1 - a1
            delta_ge1 = float(d1.mean())
            abcd_ge1_same = float(a1.mean())
            n_pair_ge1 = int(d1.size)
            n_win1 = int(np.sum(d1 > 0))
            n_tie1 = int(np.sum(d1 == 0))
            n_lose1 = int(np.sum(d1 < 0))
        else:
            delta_ge1 = abcd_ge1_same = None
            n_pair_ge1 = n_win1 = n_tie1 = n_lose1 = 0
        if pair2_ids:
            p2 = np.asarray([dict(zip(g2["ids"], g2["values"]))[i] for i in pair2_ids], dtype=np.float64)
            a2 = np.asarray([abcd_ge2_map[i] for i in pair2_ids], dtype=np.float64)
            d2 = p2 - a2
            delta_ge2 = float(d2.mean())
            abcd_ge2_same = float(a2.mean())
            n_pair_ge2 = int(d2.size)
            n_win2 = int(np.sum(d2 > 0))
            n_tie2 = int(np.sum(d2 == 0))
            n_lose2 = int(np.sum(d2 < 0))
        else:
            delta_ge2 = abcd_ge2_same = None
            n_pair_ge2 = n_win2 = n_tie2 = n_lose2 = 0
        item = {
            "pack": tag,
            "label": LABELS[tag],
            "branches": list(NAMED[tag]),
            "K": len(NAMED[tag]),
            "n_list": official_n,
            "n_ge1": g1["n"],
            "n_ge2": g2["n"] if len(NAMED[tag]) >= 2 else 0,
            "n_empty_ge1": g1["n_empty_ge1"],
            "n_error": g1["n_error"],
            "empty_ge1_ids": g1["empty_ge1_ids"],
            "error_ids": g1["error_ids"],
            "ge1_dice": ge1_mean,
            "ge2_dice": ge2_mean if len(NAMED[tag]) >= 2 else None,
            "ge2_defined": len(NAMED[tag]) >= 2,
            "delta_ge1_vs_abcd_paired": delta_ge1,
            "delta_ge2_vs_abcd_paired": delta_ge2 if len(NAMED[tag]) >= 2 else None,
            "n_paired_ge1": n_pair_ge1,
            "n_paired_ge2": n_pair_ge2 if len(NAMED[tag]) >= 2 else 0,
            "abcd_ge1_on_same_cases": abcd_ge1_same,
            "abcd_ge2_on_same_cases": abcd_ge2_same if len(NAMED[tag]) >= 2 else None,
            "ge1_win_tie_lose_vs_abcd": [n_win1, n_tie1, n_lose1],
            "ge2_win_tie_lose_vs_abcd": [n_win2, n_tie2, n_lose2] if len(NAMED[tag]) >= 2 else None,
        }
        packs_out[tag] = item
        table_rows.append(item)

    summary = {
        "ticket": "t233u",
        "created": now(),
        "elapsed_s": elapsed_s,
        "workers": workers,
        "official_list": str(OFFICIAL_LIST),
        "official_list_md5": list_md5,
        "official_list_md5_expected": OFFICIAL_LIST_MD5,
        "official_new_mbz2_results": str(OFFICIAL_RESULTS),
        "official_new_mbz2_results_md5_before": results_md5_before,
        "official_new_mbz2_results_md5_after": results_md5_after,
        "official_new_mbz2_untouched": (
            results_md5_before == OFFICIAL_RESULTS_MD5 and results_md5_after == OFFICIAL_RESULTS_MD5
        ),
        "pred_root": str(PRED_ROOT),
        "n_official": official_n,
        "n_rows": len(rows),
        "n_case_error": n_case_error,
        "n_abcd_vote_mismatch": n_abcd_mismatch,
        "mapping": {k: list(v) for k, v in NAMED.items()},
        "mapping_source": MAPPING_SOURCE,
        "vote_rule": "K=included branches; v=sum of binary masks; gej=1[v>=j], empty if j>K. ge1=VoteUnion, ge2=Vote2+.",
        "dice_protocol": "2*inter/(|p|+|g|), NaN if GT empty; eval-only target GT via t227u_case_worker (same as t227u_hdassd).",
        "hd_included": False,
        "hd_note": (
            "HD95/ASSD were not computed for the 14 packs. Dice is on the official 882 list "
            "(minus empty-ge1 / errors per pack). The t227u four-model HD watcher was left running "
            "and its 809-case partial HD means were not treated as a 882 result."
        ),
        "abcd_ge1_dice": abcd_ge1_mean,
        "abcd_ge2_dice": abcd_ge2_mean,
        "abcd_ge1_n": abcd_ge1["n"],
        "abcd_ge2_n": abcd_ge2["n"],
        "scorejson_minus_recomputed_ge1": {
            "n": len(scorejson_deltas_ge1),
            "max_abs": float(np.max(np.abs(scorejson_deltas_ge1))) if scorejson_deltas_ge1 else None,
        },
        "scorejson_minus_recomputed_ge2": {
            "n": len(scorejson_deltas_ge2),
            "max_abs": float(np.max(np.abs(scorejson_deltas_ge2))) if scorejson_deltas_ge2 else None,
        },
        "packs": packs_out,
        "case_errors": [
            {"case_id": r["case_id"], "exception": r.get("exception")}
            for r in rows if r.get("status") != "ok"
        ],
    }
    # typo fix: I stored recomputed - scorejson in the field named recomputed_abcd_*_vs_scorejson
    return summary, table_rows


def write_outputs(out: Path, rows, summary, table_rows):
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # per-case wide csv
    fields = [
        "case_id", "dataset", "organ", "status", "exception",
        "abcd_consistent_ge1", "abcd_consistent_ge2", "abcd_consistent_vote_k",
        "scorejson_ge1_dice", "scorejson_ge2_dice",
        "recomputed_abcd_ge1_vs_scorejson", "recomputed_abcd_ge2_vs_scorejson",
    ]
    for tag in PACK_ORDER:
        fields += [
            f"{tag}_status", f"{tag}_dice_ge1", f"{tag}_dice_ge2",
            f"{tag}_n_ge1", f"{tag}_n_ge2", f"{tag}_empty_ge1",
        ]
    csv_p = out / "per_case_ge1_ge2.csv"
    with csv_p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: x.get("case_id") or ""):
            row = {
                "case_id": r.get("case_id"),
                "dataset": r.get("dataset"),
                "organ": r.get("organ"),
                "status": r.get("status"),
                "exception": r.get("exception"),
                "abcd_consistent_ge1": r.get("abcd_consistent_ge1"),
                "abcd_consistent_ge2": r.get("abcd_consistent_ge2"),
                "abcd_consistent_vote_k": r.get("abcd_consistent_vote_k"),
                "scorejson_ge1_dice": fmt(r.get("scorejson_ge1_dice")),
                "scorejson_ge2_dice": fmt(r.get("scorejson_ge2_dice")),
                "recomputed_abcd_ge1_vs_scorejson": fmt(r.get("recomputed_abcd_ge1_vs_scorejson")),
                "recomputed_abcd_ge2_vs_scorejson": fmt(r.get("recomputed_abcd_ge2_vs_scorejson")),
            }
            for tag in PACK_ORDER:
                sub = (r.get("packs") or {}).get(tag) or {}
                row[f"{tag}_status"] = sub.get("status")
                row[f"{tag}_dice_ge1"] = fmt(sub.get("dice_ge1"))
                row[f"{tag}_dice_ge2"] = fmt(sub.get("dice_ge2"))
                row[f"{tag}_n_ge1"] = sub.get("n_ge1")
                row[f"{tag}_n_ge2"] = sub.get("n_ge2")
                row[f"{tag}_empty_ge1"] = sub.get("empty_ge1")
            w.writerow(row)

    # also jsonl for exact values
    with (out / "per_case.jsonl").open("w") as f:
        for r in sorted(rows, key=lambda x: x.get("case_id") or ""):
            # drop bulky traceback if present unless error
            rec = dict(r)
            if rec.get("status") == "ok":
                rec.pop("traceback", None)
            f.write(json.dumps(rec, default=str) + "\n")

    tfields = [
        "pack", "label", "branches", "K", "n_list", "n_ge1", "n_ge2",
        "n_empty_ge1", "n_error", "ge1_dice", "ge2_dice",
        "delta_ge1_vs_abcd_paired", "delta_ge2_vs_abcd_paired",
        "n_paired_ge1", "n_paired_ge2",
        "abcd_ge1_on_same_cases", "abcd_ge2_on_same_cases",
        "ge1_win_tie_lose_vs_abcd", "ge2_win_tie_lose_vs_abcd",
        "ge2_defined", "empty_ge1_ids",
    ]
    with (out / "table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tfields, extrasaction="ignore")
        w.writeheader()
        for item in table_rows:
            row = dict(item)
            row["branches"] = "+".join(item["branches"])
            row["ge1_dice"] = fmt(item["ge1_dice"])
            row["ge2_dice"] = fmt(item["ge2_dice"])
            row["delta_ge1_vs_abcd_paired"] = fmt(item["delta_ge1_vs_abcd_paired"])
            row["delta_ge2_vs_abcd_paired"] = fmt(item["delta_ge2_vs_abcd_paired"])
            row["abcd_ge1_on_same_cases"] = fmt(item["abcd_ge1_on_same_cases"])
            row["abcd_ge2_on_same_cases"] = fmt(item["abcd_ge2_on_same_cases"])
            row["ge1_win_tie_lose_vs_abcd"] = ",".join(str(x) for x in item["ge1_win_tie_lose_vs_abcd"])
            if item["ge2_win_tie_lose_vs_abcd"] is None:
                row["ge2_win_tie_lose_vs_abcd"] = ""
            else:
                row["ge2_win_tie_lose_vs_abcd"] = ",".join(str(x) for x in item["ge2_win_tie_lose_vs_abcd"])
            row["empty_ge1_ids"] = ";".join(item.get("empty_ge1_ids") or [])
            w.writerow(row)

    # markdown table with full precision
    lines = [
        "# t233u new_mbz3 E2-pack ge1/ge2 Dice vs four-model (ABCD)",
        "",
        f"Created: {summary['created']} (Asia/Shanghai)",
        "",
        "## Mapping",
        "",
        "A=SAX2D, B=SAX3D, C=LAX2D, D=LAX3D.",
        "",
        f"Source: {summary['mapping_source']}",
        "",
        "## Notes",
        "",
        f"- Official 882 list md5 `{summary['official_list_md5']}` (expected `{OFFICIAL_LIST_MD5}`).",
        f"- Official new_mbz2 results.csv md5 before `{summary['official_new_mbz2_results_md5_before']}`, after `{summary['official_new_mbz2_results_md5_after']}` (expected `{OFFICIAL_RESULTS_MD5}`); untouched={summary['official_new_mbz2_untouched']}.",
        f"- ABCD VoteUnion(ge1) mean = {fmt(summary['abcd_ge1_dice'])} (N={summary['abcd_ge1_n']}).",
        f"- ABCD Vote2+(ge2) mean = {fmt(summary['abcd_ge2_dice'])} (N={summary['abcd_ge2_n']}).",
        f"- {summary['hd_note']}",
        "- Deltas are paired: pack mean minus ABCD mean on the same valid cases, not pack mean minus the 882-case ABCD mean if N differs.",
        "- For single-branch packs (K=1), Vote2+ is empty by the locked degraded-vote rule (j>K); ge2 Dice is left blank / null, not scored as 0.",
        "",
        "## Table",
        "",
        "| pack | K | N_ge1 | ge1 Dice | Δge1 vs ABCD (paired) | N_ge2 | ge2 Dice | Δge2 vs ABCD (paired) | n_empty_ge1 | n_error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in table_rows:
        lines.append(
            "| {pack} | {K} | {n_ge1} | {ge1} | {d1} | {n_ge2} | {ge2} | {d2} | {ne} | {err} |".format(
                pack=item["pack"],
                K=item["K"],
                n_ge1=item["n_ge1"],
                ge1=fmt(item["ge1_dice"]) or "—",
                d1=fmt(item["delta_ge1_vs_abcd_paired"]) or "—",
                n_ge2=item["n_ge2"] if item["ge2_defined"] else "—",
                ge2=fmt(item["ge2_dice"]) or "—",
                d2=fmt(item["delta_ge2_vs_abcd_paired"]) or "—",
                ne=item["n_empty_ge1"],
                err=item["n_error"],
            )
        )
    lines.append("")
    empty_notes = []
    for item in table_rows:
        if item["empty_ge1_ids"]:
            empty_notes.append(f"- {item['pack']}: empty_ge1 {item['empty_ge1_ids']}")
        if item["error_ids"]:
            empty_notes.append(f"- {item['pack']}: errors {item['error_ids']}")
    if summary["case_errors"]:
        empty_notes.append(f"- case-level errors: {summary['case_errors']}")
    if empty_notes:
        lines.append("## Empty / error cases")
        lines.append("")
        lines.extend(empty_notes)
        lines.append("")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    return csv_p


def write_protocol(out: Path):
    text = f"""# PROTOCOL: t233u new_mbz3 14 E2-pack ge1/ge2 Dice

Date: 2026-12-02 (Asia/Shanghai)
Ticket: t233u
Output (ADD-only): {OUT_ROOT}

## Question
Compute VoteUnion(ge1) and Vote2+(ge2) Dice for the 14 leave-one/two/three-branch
E2 packs on new_mbz3 predictions, and compare each pack with the full four-model
(ABCD) ge1/ge2 on the same official 882 cases.

This is not a new official pack. Official remains new_mbz2 at
/data/t411_882/new_mbz2/ (results.csv md5 {OFFICIAL_RESULTS_MD5}).
This run never writes under /data/t411_882/.

## Mapping (not invented)
Locked t213u / DTEF12 E2 protocol in dtef12/code/e2_revote_packs.py:

- A = sax2d
- B = sax3d
- C = lax2d
- D = lax3d
- AB = sax2d+sax3d (SAX-only)
- AC = sax2d+lax2d (2D-only)
- AD = sax2d+lax3d
- BC = sax3d+lax2d
- BD = sax3d+lax3d (3D-only)
- CD = lax2d+lax3d (LAX-only)
- ABC = sax2d+sax3d+lax2d (LOO-lax3d)
- ABD = sax2d+sax3d+lax3d (LOO-lax2d)
- ACD = sax2d+lax2d+lax3d (LOO-sax3d)
- BCD = sax3d+lax2d+lax3d (LOO-sax2d)
- ABCD = all four (full four-model)

## Vote rule
K = number of included branches.
v = sum of included binary masks.
M_j = 1[v >= j] for j=1..4; if j > K, M_j is all False.
ge1 = VoteUnion (v>=1); ge2 = Vote2+ (v>=2).
For K=1, ge2 is empty by rule and Dice_ge2 is recorded as null, not 0.

## Predictions and GT
- Predictions: {PRED_ROOT}/cases/<case_id>/*_ge14.npz (keys sax2d,sax3d,lax2d,lax3d).
- Case list: {OFFICIAL_LIST} (md5 {OFFICIAL_LIST_MD5}).
- Target GT is evaluation-only, loaded exactly as t227u_hdassd.py via t227u_case_worker.
- Donor GT is not used at this scoring step (already baked into how new_mbz3 SAX2D was trained / how windows were built at inference).

## Metrics
- Dice only, full official 882 (minus empty-ge1 / errors, disclosed per pack).
- Formula: 2*inter/(|p|+|g|), NaN if GT empty (same as t227u / t411).
- HD95/ASSD are not computed here, so as not to compete with the still-running t227u_hdassd watcher and not to present partial HD as a 882 result.

## Compute
- CPU only. Nice 10. Small process pool (default 4) so the t227u HD watcher (8 workers) is not starved.
- Do not touch GPU0-3 (t229u) or GPU4-7 (2.1 nnUNet).
"""
    (out / "PROTOCOL.md").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_ROOT))
    args = ap.parse_args()
    try:
        os.nice(10)
    except Exception:
        pass

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "score.pid").write_text(str(os.getpid()) + "\n")
    write_protocol(out)

    list_md5 = file_md5(OFFICIAL_LIST)
    results_md5_before = file_md5(OFFICIAL_RESULTS)
    print(f"[t233u] start at={now()} workers={args.workers}", flush=True)
    print(f"[t233u] official_list_md5={list_md5} expected={OFFICIAL_LIST_MD5}", flush=True)
    print(f"[t233u] new_mbz2_results_md5_before={results_md5_before} expected={OFFICIAL_RESULTS_MD5}", flush=True)
    if list_md5 != OFFICIAL_LIST_MD5:
        raise SystemExit(f"official 882 list md5 mismatch: {list_md5}")
    if results_md5_before != OFFICIAL_RESULTS_MD5:
        print("[t233u] WARNING: official results.csv md5 already differs; will not write there anyway", flush=True)

    case_ids = load_official_ids()
    if args.limit:
        case_ids = case_ids[: args.limit]
    if len(case_ids) != 882 and not args.limit:
        print(f"[t233u] WARNING unexpected official n={len(case_ids)}", flush=True)

    t0 = time.time()
    rows = []
    nfail = 0
    jsonl_live = out / "logs" / "cases_live.jsonl"
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex, jsonl_live.open("w") as fout:
        futs = {ex.submit(score_one, cid): cid for cid in case_ids}
        done = 0
        for fut in as_completed(futs):
            cid = futs[fut]
            done += 1
            try:
                rec = fut.result()
            except Exception:
                rec = {"case_id": cid, "status": "error", "exception": traceback.format_exc(), "packs": {}}
            if rec.get("status") != "ok":
                nfail += 1
            rows.append(rec)
            fout.write(json.dumps({k: rec[k] for k in rec if k != "packs"}, default=str) + "\n")
            fout.flush()
            if done % 20 == 0 or done == len(case_ids) or rec.get("status") != "ok":
                print(
                    f"[t233u] {done}/{len(case_ids)} fail={nfail} last={cid} "
                    f"status={rec.get('status')} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    elapsed = round(time.time() - t0, 1)
    results_md5_after = file_md5(OFFICIAL_RESULTS)
    summary, table_rows = summarize(
        rows, official_n=len(case_ids), list_md5=list_md5,
        results_md5_before=results_md5_before, results_md5_after=results_md5_after,
        elapsed_s=elapsed, workers=args.workers,
    )
    write_outputs(out, rows, summary, table_rows)
    (out / "DONE").write_text(json.dumps({"finished": now(), "elapsed_s": elapsed, "n": len(rows)}, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in (
        "created", "elapsed_s", "n_official", "n_rows", "n_case_error",
        "n_abcd_vote_mismatch", "abcd_ge1_dice", "abcd_ge2_dice",
        "abcd_ge1_n", "abcd_ge2_n", "official_new_mbz2_untouched",
        "hd_included",
    )}, indent=2), flush=True)
    print("[t233u] ALL_DONE", now(), flush=True)


if __name__ == "__main__":
    main()

