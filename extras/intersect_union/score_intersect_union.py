#!/usr/bin/env python3
"""t290u: v7.1 A6 intersect/union with new_mbz3 with-TTA ge1/ge2; Dice only."""
from __future__ import annotations
import csv, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("/data/zhengquanxin/t290u_v71_ge_intersect_union_20261207")
ABL = Path("/data/zhengquanxin/t284u_v71_ablation_882_20261207")
CODE = ABL / "code"
sys.path.insert(0, str(CODE))
from image_io import load, check_grid
from evaluate import metrics
from refine import labels

FALLBACK = "amos_ct_0156_rkidney"
EPS = 1e-12
N_WORKERS = max(8, min(48, (os.cpu_count() or 16) - 2))


def wtl(delta: np.ndarray):
    d = np.asarray(delta, float)
    W = int(np.sum(d > EPS))
    L = int(np.sum(d < -EPS))
    T = int(len(d) - W - L)
    wr = (W / (W + L)) if (W + L) else float("nan")
    return W, T, L, wr


def score_one(case_id: str):
    p = ABL / "runs_882" / case_id
    meta = json.loads((p / "result.json").read_text())
    organ = meta.get("organ")
    dataset = meta.get("dataset")
    vote2 = float(meta["vote2_dice"])
    a6_dice = None
    if meta.get("status") == "ok" and "arms_meta" in meta and "A6" in meta["arms_meta"]:
        a6_dice = float(meta["arms_meta"]["A6"]["dice"])

    row = {
        "case_id": case_id,
        "organ": organ,
        "dataset": dataset,
        "status": meta.get("status"),
        "used_fallback": 0,
        "vote2_dice": vote2,
        "a6_dice": a6_dice,
        "ge1_dice": None,
        "ge2_dice": None,
        "inter_ge1_dice": None,
        "union_ge1_dice": None,
        "inter_ge2_dice": None,
        "union_ge2_dice": None,
        "a6_outside_ge1": None,
        "a6_outside_ge2": None,
        "note": "",
    }

    if case_id == FALLBACK or meta.get("status") != "ok":
        # Protocol: all arms = Vote2; deltas 0; tie
        row.update(
            used_fallback=1,
            a6_dice=vote2,
            ge1_dice=vote2,  # filled later from t233 if available; fallback placeholder
            ge2_dice=vote2,
            inter_ge1_dice=vote2,
            union_ge1_dice=vote2,
            inter_ge2_dice=vote2,
            union_ge2_dice=vote2,
            a6_outside_ge1=0,
            a6_outside_ge2=0,
            note="fallback_vote2_all_combos_eq_vote2",
        )
        return row

    try:
        a6 = load(p / "A6" / "refined.nii.gz")
        g1 = load(p / "shared" / "ge1.nii.gz")
        g2 = load(p / "shared" / "ge2.nii.gz")
        check_grid(a6, g1)
        check_grid(a6, g2)
        gt = load(meta["gt"])
        check_grid(a6, gt)
        t = labels(gt.array, meta.get("gt_labels"))
        m = a6.array > 0
        x = g1.array > 0
        y = g2.array > 0
        out1 = int((m & ~x).sum())
        out2 = int((m & ~y).sum())
        sp = a6.spacing
        d_a6 = metrics(m, t, sp)["dice"]
        d_g1 = metrics(x, t, sp)["dice"]
        d_g2 = metrics(y, t, sp)["dice"]
        d_i1 = metrics(m & x, t, sp)["dice"]
        d_u1 = metrics(m | x, t, sp)["dice"]
        d_i2 = metrics(m & y, t, sp)["dice"]
        d_u2 = metrics(m | y, t, sp)["dice"]
        # sanity vs stored
        if a6_dice is not None and abs(d_a6 - a6_dice) > 1e-9:
            row["note"] = f"a6_rescore_diff={d_a6-a6_dice}"
        if abs(d_g2 - vote2) > 1e-9:
            row["note"] = (row["note"] + ";" if row["note"] else "") + f"ge2_vs_vote2_diff={d_g2-vote2}"
        row.update(
            a6_dice=d_a6,
            ge1_dice=d_g1,
            ge2_dice=d_g2,
            inter_ge1_dice=d_i1,
            union_ge1_dice=d_u1,
            inter_ge2_dice=d_i2,
            union_ge2_dice=d_u2,
            a6_outside_ge1=out1,
            a6_outside_ge2=out2,
        )
        if out1 == 0:
            # exact set identities
            if abs(d_i1 - d_a6) > 1e-12 or abs(d_u1 - d_g1) > 1e-12:
                row["note"] = (row["note"] + ";" if row["note"] else "") + "ge1_identity_mismatch"
        return row
    except Exception as e:
        row["status"] = "score_fail"
        row["note"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()[-2000:]
        return row


def main():
    t0 = time.time()
    cases = []
    for p in sorted((ABL / "runs_882").iterdir()):
        if not p.is_dir() or ".fail_" in p.name:
            continue
        if (p / "result.json").exists():
            cases.append(p.name)
    assert len(cases) == 882, len(cases)

    rows = []
    fails = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(score_one, c): c for c in cases}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            if r.get("status") not in ("ok", "fail") or r.get("status") == "score_fail":
                if r.get("status") == "score_fail":
                    fails.append(r["case_id"])
            if i % 50 == 0 or i == len(cases):
                print(f"progress {i}/{len(cases)} fails={len(fails)}", flush=True)

    df = pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True)
    # For fallback case, replace ge1 with true ge1 from t233 (honest disclosure: combos forced to vote2)
    t233 = pd.read_csv("/data/zhengquanxin/t233u_new_mbz3_e2packs_ge1ge2_20261202/per_case_ge1_ge2.csv")[
        ["case_id", "scorejson_ge1_dice", "scorejson_ge2_dice"]
    ]
    df = df.merge(t233, on="case_id", how="left")
    # Prefer freshly scored ge1/ge2; for fallback keep vote2 on combos but record true ge1/ge2 refs
    df["ge1_ref_scorejson"] = df["scorejson_ge1_dice"]
    df["ge2_ref_scorejson"] = df["scorejson_ge2_dice"]
    # where we scored, check agreement with scorejson
    okm = df["used_fallback"] == 0
    df.loc[okm, "ge1_vs_scorejson_abs"] = (df.loc[okm, "ge1_dice"] - df.loc[okm, "ge1_ref_scorejson"]).abs()
    df.loc[okm, "ge2_vs_scorejson_abs"] = (df.loc[okm, "ge2_dice"] - df.loc[okm, "ge2_ref_scorejson"]).abs()

    per_path = OUT / "tables" / "per_case_intersect_union_882.csv"
    df.to_csv(per_path, index=False)

    combos = [
        ("A6", "a6_dice"),
        ("ge1", "ge1_dice"),
        ("ge2", "ge2_dice"),
        ("A6_inter_ge1", "inter_ge1_dice"),
        ("A6_union_ge1", "union_ge1_dice"),
        ("A6_inter_ge2", "inter_ge2_dice"),
        ("A6_union_ge2", "union_ge2_dice"),
    ]
    # For fallback, ge1_dice was set to vote2 for combo equality; for reporting bare ge1 mean use scorejson
    # But for A6_union_ge1 identity: on fallback we forced vote2; disclose separately.
    a0 = df["vote2_dice"].to_numpy()
    summary_rows = []
    for name, col in combos:
        # For bare ge1/ge2 reporting use scored values; fallback uses vote2 in col which is wrong for bare ge1.
        if name == "ge1":
            vals = df["ge1_ref_scorejson"].to_numpy(float)
        elif name == "ge2":
            vals = df["ge2_ref_scorejson"].to_numpy(float)
        else:
            vals = df[col].to_numpy(float)
        # Ensure fallback combos are vote2
        if name.startswith("A6_") or name == "A6":
            vals = vals.copy()
            fb = df["case_id"] == FALLBACK
            vals[fb.to_numpy()] = df.loc[fb, "vote2_dice"].to_numpy(float)

        delta_a0 = vals - a0
        W, T, L, wr = wtl(delta_a0)
        a6v = df["a6_dice"].to_numpy(float)
        a6v = a6v.copy()
        fb = df["case_id"] == FALLBACK
        a6v[fb.to_numpy()] = df.loc[fb, "vote2_dice"].to_numpy(float)
        delta_a6 = vals - a6v
        W6, T6, L6, wr6 = wtl(delta_a6)
        summary_rows.append(
            {
                "combo": name,
                "n": int(len(vals)),
                "dice_mean": float(np.mean(vals)),
                "dice_std": float(np.std(vals, ddof=1)),
                "delta_vs_A0_mean": float(np.mean(delta_a0)),
                "W_vs_A0": W,
                "T_vs_A0": T,
                "L_vs_A0": L,
                "winrate_excl_tie_vs_A0": wr,
                "delta_vs_A6_mean": float(np.mean(delta_a6)),
                "W_vs_A6": W6,
                "T_vs_A6": T6,
                "L_vs_A6": L6,
                "winrate_excl_tie_vs_A6": wr6,
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT / "tables" / "summary_combos.csv", index=False)

    # identities
    id_notes = {
        "A6_subset_ge1_ok_cases": int((df.loc[okm, "a6_outside_ge1"] == 0).sum()),
        "A6_subset_ge1_all_ok": bool((df.loc[okm, "a6_outside_ge1"] == 0).all()),
        "max_abs_inter_ge1_minus_A6": float((df.loc[okm, "inter_ge1_dice"] - df.loc[okm, "a6_dice"]).abs().max()),
        "max_abs_union_ge1_minus_ge1": float((df.loc[okm, "union_ge1_dice"] - df.loc[okm, "ge1_dice"]).abs().max()),
        "max_ge1_vs_scorejson": float(df.loc[okm, "ge1_vs_scorejson_abs"].max()) if okm.any() else None,
        "max_ge2_vs_scorejson": float(df.loc[okm, "ge2_vs_scorejson_abs"].max()) if okm.any() else None,
        "n_a6_outside_ge2": int((df.loc[okm, "a6_outside_ge2"] > 0).sum()),
        "fallback_case": FALLBACK,
        "fallback_policy": "all combos = Vote2; delta=0; counted as tie vs A0 and vs A6",
        "n_workers": N_WORKERS,
        "elapsed_sec": time.time() - t0,
        "score_fails": fails,
    }
    (OUT / "tables" / "identity_audit.json").write_text(json.dumps(id_notes, indent=2))
    (OUT / "tables" / "headlines.json").write_text(
        json.dumps({"summary": summary_rows, "identity": id_notes}, indent=2)
    )
    print(sum_df.to_string(index=False))
    print(json.dumps(id_notes, indent=2))
    print("wrote", per_path)


if __name__ == "__main__":
    main()
