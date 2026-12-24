#!/usr/bin/env python3
"""t284u aggregate ablation metrics. ADD-only under tables/aggregate_20261207/."""
from __future__ import annotations
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("/data/zhengquanxin/t284u_v71_ablation_882_20261207")
RUNS = OUT / "runs_882"
ROSTER = Path("/root/work/backup/lunwen/per_case_nonbladder_882.csv")
DEST = OUT / "tables" / "aggregate_20261207"
ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A5b", "A6"]
N_BOOT = 10000
SEED = 0

def bootstrap_ci(vals, n=N_BOOT, seed=SEED):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return None, None, None
    rng = np.random.RandomState(seed)
    N = len(vals)
    means = np.empty(n, float)
    for i in range(n):
        means[i] = vals[rng.randint(0, N, N)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)

def wtl(a, b, higher_better=True, eps=0.0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if higher_better:
        w = int(np.sum(a > b + eps)); l = int(np.sum(a < b - eps)); t = int(np.sum(np.abs(a - b) <= eps))
    else:
        w = int(np.sum(a < b - eps)); l = int(np.sum(a > b + eps)); t = int(np.sum(np.abs(a - b) <= eps))
    return w, t, l

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5(ROSTER.read_bytes()).hexdigest()
    assert h == "16da48dde1c18a89f19c214ddda94ce2", h
    roster = pd.read_csv(ROSTER)
    assert len(roster) == 882

    rows = []
    notes = []
    for _, r in roster.iterrows():
        cid = str(r.case_id); organ = str(r.organ); dataset = str(r.dataset)
        cdir = RUNS / cid
        # never use smoke backup
        if ".fail_" in cid:
            continue
        rj = cdir / "result.json"
        pcm = cdir / "per_case_metrics.csv"
        if not rj.exists():
            notes.append(f"missing_result:{cid}")
            continue
        meta = json.loads(rj.read_text())
        status = meta.get("status")
        v2_dice = meta.get("vote2_dice")
        v2_hd = meta.get("vote2_hd95")
        v2_assd = meta.get("vote2_assd")
        modality = "CT" if dataset in ("AMOS_CT", "LiTS") else ("MRI" if dataset in ("AMOS_MRI", "MM-WHS") else "UNK")

        if status != "ok" or not pcm.exists():
            # Vote2 fallback for all arms (0156_rkidney)
            notes.append(f"fallback_vote2:{cid}:{meta.get('error')}")
            for arm in ARMS:
                rows.append({
                    "case_id": cid, "organ": organ, "dataset": dataset, "modality": modality,
                    "arm": arm, "method": "ge2" if arm == "A0" else "fallback_vote2",
                    "is_primary": 1, "dice": v2_dice, "hd95_mm": v2_hd, "assd_mm": v2_assd,
                    "status": "fallback_vote2", "selected": "fallback_vote2",
                    "used_fallback": 1, "run_status": status,
                })
            continue

        df = pd.read_csv(pcm)
        prim = df[df["is_primary"] == 1].copy() if "is_primary" in df.columns else df.copy()
        # keep only known arms
        prim = prim[prim["arm"].isin(ARMS)]
        got = set(prim["arm"].astype(str))
        for arm in ARMS:
            if arm not in got:
                # missing arm -> vote2 fallback for that arm only
                notes.append(f"missing_arm:{cid}:{arm}")
                rows.append({
                    "case_id": cid, "organ": organ, "dataset": dataset, "modality": modality,
                    "arm": arm, "method": "fallback_vote2", "is_primary": 1,
                    "dice": v2_dice, "hd95_mm": v2_hd, "assd_mm": v2_assd,
                    "status": "fallback_vote2", "selected": "fallback_vote2",
                    "used_fallback": 1, "run_status": status,
                })
                continue
            row = prim[prim["arm"] == arm].iloc[0]
            rows.append({
                "case_id": cid, "organ": organ, "dataset": dataset, "modality": modality,
                "arm": arm, "method": row.get("method"),
                "is_primary": 1,
                "dice": float(row["dice"]) if pd.notna(row["dice"]) else None,
                "hd95_mm": float(row["hd95_mm"]) if pd.notna(row.get("hd95_mm")) else None,
                "assd_mm": float(row["assd_mm"]) if pd.notna(row.get("assd_mm")) else None,
                "status": row.get("status", "ok"),
                "selected": row.get("selected"),
                "used_fallback": 0, "run_status": status,
            })

    per = pd.DataFrame(rows)
    # ensure one row per case/arm
    assert per.groupby(["case_id", "arm"]).size().max() == 1
    n_cases = per["case_id"].nunique()
    assert n_cases == 882, n_cases
    per.to_csv(DEST / "per_case_primary_882.csv", index=False)

    # wide table for pairing
    wide = {}
    for arm in ARMS:
        sub = per[per.arm == arm].set_index("case_id")
        wide[arm] = sub
    meta_cols = per.drop_duplicates("case_id").set_index("case_id")[["organ", "dataset", "modality", "used_fallback"]]

    # overall means
    mean_rows = []
    for arm in ARMS:
        for metric, col, lower in (("dice", "dice", False), ("hd95", "hd95_mm", True), ("assd", "assd_mm", True)):
            vals = pd.to_numeric(wide[arm][col], errors="coerce")
            mean, lo, hi = bootstrap_ci(vals.to_numpy())
            mean_rows.append({
                "arm": arm, "metric": metric, "n": int(vals.notna().sum()),
                "n_undefined": int(vals.isna().sum()),
                "mean": mean, "ci95_lo": lo, "ci95_hi": hi,
                "median": float(vals.median()) if vals.notna().any() else None,
            })
    means = pd.DataFrame(mean_rows)
    means.to_csv(DEST / "arm_means_ci.csv", index=False)

    # deltas vs A0 + WTL
    a0 = wide["A0"]
    delta_rows = []
    wtl_rows = []
    for arm in ARMS:
        if arm == "A0":
            continue
        for metric, col, higher in (("dice", "dice", True), ("hd95", "hd95_mm", False), ("assd", "assd_mm", False)):
            va = pd.to_numeric(wide[arm][col], errors="coerce")
            vb = pd.to_numeric(a0[col], errors="coerce")
            # align by case_id index
            both = va.notna() & vb.notna()
            # for fallback cases, values equal => delta 0 already
            dlt = (va[both] - vb[both]).to_numpy()
            mean, lo, hi = bootstrap_ci(dlt)
            w, t, l = wtl(va[both].to_numpy(), vb[both].to_numpy(), higher_better=higher)
            finite = dlt[np.isfinite(dlt)]
            pos = finite[finite > 0]; neg = finite[finite < 0]
            delta_rows.append({
                "arm": arm, "vs": "A0", "metric": metric, "n": int(both.sum()),
                "mean_delta": mean, "ci95_lo": lo, "ci95_hi": hi,
                "median_delta": float(np.median(finite)) if len(finite) else None,
                "q1_delta": float(np.percentile(finite, 25)) if len(finite) else None,
                "q3_delta": float(np.percentile(finite, 75)) if len(finite) else None,
                "mean_improve": float(pos.mean()) if len(pos) else None,
                "mean_degrade": float(neg.mean()) if len(neg) else None,
                "max_degrade": float(neg.min()) if len(neg) else None,
                "n_improve": int(len(pos)), "n_degrade": int(len(neg)), "n_tie_zero_delta": int((finite == 0).sum()),
            })
            wtl_rows.append({
                "arm": arm, "vs": "A0", "metric": metric, "n": int(both.sum()),
                "win": w, "tie": t, "loss": l,
                "win_rate_excl_tie": (w / (w + l)) if (w + l) else None,
            })
    deltas = pd.DataFrame(delta_rows); deltas.to_csv(DEST / "arm_delta_vs_A0_ci.csv", index=False)
    wtldf = pd.DataFrame(wtl_rows); wtldf.to_csv(DEST / "arm_wtl_vs_A0.csv", index=False)

    # extra required pairs from plan
    pairs = [("A6","A1","A6-A1"),("A6","A3","A6-A3"),("A4","A6","A4-A6"),("A5","A1","A5-A1"),
             ("A5b","A0","A5b-A0"),("A5b","A1","A5b-A1"),("A5","A5b","A5-A5b")]
    pair_rows = []
    for left, right, name in pairs:
        for metric, col, higher in (("dice","dice",True),("hd95","hd95_mm",False),("assd","assd_mm",False)):
            va = pd.to_numeric(wide[left][col], errors="coerce")
            vb = pd.to_numeric(wide[right][col], errors="coerce")
            both = va.notna() & vb.notna()
            dlt = (va[both] - vb[both]).to_numpy()
            mean, lo, hi = bootstrap_ci(dlt)
            w, t, l = wtl(va[both].to_numpy(), vb[both].to_numpy(), higher_better=higher)
            pair_rows.append({
                "pair": name, "left": left, "right": right, "metric": metric, "n": int(both.sum()),
                "mean_delta": mean, "ci95_lo": lo, "ci95_hi": hi, "win": w, "tie": t, "loss": l,
            })
    pd.DataFrame(pair_rows).to_csv(DEST / "paired_extra_stats.csv", index=False)

    # strata
    strata_rows = []
    base = meta_cols.copy()
    for arm in ARMS:
        base[f"{arm}_dice"] = wide[arm]["dice"]
        base[f"{arm}_hd95"] = wide[arm]["hd95_mm"]
        base[f"{arm}_assd"] = wide[arm]["assd_mm"]
    for col in ("organ", "dataset", "modality"):
        for key, sub_idx in base.groupby(col).groups.items():
            sub = base.loc[sub_idx]
            for arm in ARMS:
                for metric, scol in (("dice", f"{arm}_dice"), ("hd95", f"{arm}_hd95"), ("assd", f"{arm}_assd")):
                    vals = pd.to_numeric(sub[scol], errors="coerce")
                    mean, lo, hi = bootstrap_ci(vals.to_numpy())
                    strata_rows.append({
                        "stratum_type": col, "stratum": key, "arm": arm, "metric": metric,
                        "n": int(vals.notna().sum()), "mean": mean, "ci95_lo": lo, "ci95_hi": hi,
                    })
                # delta vs A0 dice
                if arm != "A0":
                    va = pd.to_numeric(sub[f"{arm}_dice"], errors="coerce")
                    vb = pd.to_numeric(sub["A0_dice"], errors="coerce")
                    both = va.notna() & vb.notna()
                    dlt = (va[both] - vb[both]).to_numpy()
                    mean, lo, hi = bootstrap_ci(dlt)
                    w, t, l = wtl(va[both].to_numpy(), vb[both].to_numpy(), True)
                    strata_rows.append({
                        "stratum_type": col, "stratum": key, "arm": arm, "metric": "delta_dice_vs_A0",
                        "n": int(both.sum()), "mean": mean, "ci95_lo": lo, "ci95_hi": hi,
                        "win": w, "tie": t, "loss": l,
                    })
    pd.DataFrame(strata_rows).to_csv(DEST / "strata_organ_dataset_modality.csv", index=False)

    # compact paper table
    paper = []
    for arm in ARMS:
        rec = {"arm": arm}
        for metric in ("dice", "hd95", "assd"):
            r = means[(means.arm == arm) & (means.metric == metric)].iloc[0]
            rec[f"{metric}_mean"] = r["mean"]; rec[f"{metric}_ci95_lo"] = r["ci95_lo"]; rec[f"{metric}_ci95_hi"] = r["ci95_hi"]
        if arm != "A0":
            for metric in ("dice", "hd95", "assd"):
                r = deltas[(deltas.arm == arm) & (deltas.metric == metric)].iloc[0]
                rec[f"delta_{metric}_vs_A0"] = r["mean_delta"]
                rec[f"delta_{metric}_ci95_lo"] = r["ci95_lo"]; rec[f"delta_{metric}_ci95_hi"] = r["ci95_hi"]
                w = wtldf[(wtldf.arm == arm) & (wtldf.metric == metric)].iloc[0]
                rec[f"wtl_{metric}"] = f"{int(w.win)}/{int(w.tie)}/{int(w.loss)}"
        paper.append(rec)
    paper_df = pd.DataFrame(paper)
    paper_df.to_csv(DEST / "paper_fillin_table.csv", index=False)

    # fallback summary
    fb_cases = sorted({n.split(":",1)[1].split(":")[0] for n in notes if n.startswith("fallback_vote2:")})
    # better extract
    fb_cases = []
    for n in notes:
        if n.startswith("fallback_vote2:"):
            fb_cases.append(n.split(":", 2)[1])
    fb_cases = sorted(set(fb_cases))
    pd.DataFrame({"case_id": fb_cases, "treatment": "all_arms_eq_vote2_delta0_tie"}).to_csv(DEST / "fallback_cases.csv", index=False)

    readme = f"""# t284u ablation aggregate (2026-12-07)

## Protocol
- Queue: 882 organ-cases, roster md5 `16da48dde1c18a89f19c214ddda94ce2`
- Exclude smoke backup dir `amos_ct_0011_spleen.fail_*`
- Primary metrics from each case `per_case_metrics.csv` where `is_primary==1`
- ASSD uses `assd_mm` = 0.5*[mean(pred->GT)+mean(GT->pred)], NOT `assd_pooled_mm`
- HD95: merged bidirectional surface distances, 95th percentile
- Empty surfaces remain undefined (NaN), never filled with 0
- Failures / Vote2 fallback: all arms equal Vote2; deltas = 0; counted as ties
- Known fallback: `amos_ct_0156_rkidney` (Empty target mask)
- Bootstrap: {N_BOOT} resamples, numpy RandomState({SEED}), 2.5/97.5
- No test-set tuning; ADD-only aggregate files

## Counts
- cases: {n_cases}
- fallback_vote2 cases: {len(fb_cases)} ({', '.join(fb_cases) if fb_cases else 'none'})
- notes: {len(notes)}

## Files
- per_case_primary_882.csv
- arm_means_ci.csv
- arm_delta_vs_A0_ci.csv
- arm_wtl_vs_A0.csv
- paired_extra_stats.csv
- strata_organ_dataset_modality.csv
- paper_fillin_table.csv
- fallback_cases.csv
- headlines.json
"""
    (DEST / "README.md").write_text(readme)

    def grab_mean(arm, metric):
        return means[(means.arm == arm) & (means.metric == metric)].iloc[0].to_dict()
    def grab_delta(arm, metric):
        return deltas[(deltas.arm == arm) & (deltas.metric == metric)].iloc[0].to_dict()
    def grab_wtl(arm, metric):
        return wtldf[(wtldf.arm == arm) & (wtldf.metric == metric)].iloc[0].to_dict()

    head = {
        "n": int(n_cases),
        "fallback_cases": fb_cases,
        "A0_dice": grab_mean("A0", "dice"),
        "A6_dice": grab_mean("A6", "dice"),
        "A6_hd95": grab_mean("A6", "hd95"),
        "A6_assd": grab_mean("A6", "assd"),
        "arms_dice_mean": {a: grab_mean(a, "dice")["mean"] for a in ARMS},
        "arms_delta_dice_vs_A0": {a: grab_delta(a, "dice")["mean_delta"] for a in ARMS if a != "A0"},
        "arms_wtl_dice_vs_A0": {a: f"{int(grab_wtl(a,'dice')['win'])}/{int(grab_wtl(a,'dice')['tie'])}/{int(grab_wtl(a,'dice')['loss'])}" for a in ARMS if a != "A0"},
        "dest": str(DEST),
        "notes_sample": notes[:20],
    }
    (DEST / "headlines.json").write_text(json.dumps(head, indent=2, default=float))
    # also a flat printable summary
    lines = ["arm,dice_mean,delta_dice_vs_A0,wtl_dice,hd95_mean,assd_mean"]
    for arm in ARMS:
        dmean = grab_mean(arm, "dice")["mean"]
        hmean = grab_mean(arm, "hd95")["mean"]
        amean = grab_mean(arm, "assd")["mean"]
        if arm == "A0":
            lines.append(f"{arm},{dmean},0,,{hmean},{amean}")
        else:
            dd = grab_delta(arm, "dice")["mean_delta"]
            ww = grab_wtl(arm, "dice")
            lines.append(f"{arm},{dmean},{dd},{int(ww['win'])}/{int(ww['tie'])}/{int(ww['loss'])},{hmean},{amean}")
    (DEST / "headline_table.csv").write_text("\n".join(lines) + "\n")
    print(json.dumps(head, indent=2, default=float))
    print("WROTE", DEST)

if __name__ == "__main__":
    main()
