#!/usr/bin/env python3
"""t279u: v7.1 MA-DB-NSC-Guarded-SDF with new_mbz3 Vote2 (ge2) as coarse input.

Fixes vs prior trees:
  - PACK = new_mbz3 (not new_mbz2); refine --ge2 = pack Vote2 (ge2), NOT VoteUnion
  - export_ge: when shape[0]==shape[2] (square FOV), force transpose(2,1,0)
    even if arr.shape==shape (because shape==shape[::-1] makes identity wrong)
  - LiTS gt_labels = [1] only (liver parenchyma; align new_mbz3 Vote2 scoring)
  - LiTS max_crop_voxels=80e6, max_graph_voxels=3e6 (raise MemoryError budget)
  - Other datasets max_crop_voxels at least 40e6
Does NOT write t271/t560 trees. CPU only. ADD-only under t279u OUT.
"""
from __future__ import annotations
import csv, json, os, subprocess, sys, time, traceback, hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

COMBO = __import__("os").environ.get("T295_COMBO", "ABC")
NAMED = {
    "ABC": ("sax2d", "sax3d", "lax2d"),
    "ABD": ("sax2d", "sax3d", "lax3d"),
    "ACD": ("sax2d", "lax2d", "lax3d"),
    "BCD": ("sax3d", "lax2d", "lax3d"),
}
OUT = Path('/data/zhengquanxin/t295u_v71_3model_newmbz3_20261207') / ('combo_' + COMBO)
PACK = Path('/data/zhengquanxin/work/backup/lunwen/src_fuxian/t227u_new_mbz3_tta882_20261201/out/new_mbz3/cases')
RESULTS_CSV = Path('/data/zhengquanxin/work/backup/lunwen/src_fuxian/t227u_new_mbz3_tta882_20261201/out/new_mbz3/results.csv')
CSV = Path('/root/work/backup/lunwen/per_case_nonbladder_882.csv')
AMOS = Path('/data/zhengquanxin/work/backup/lunwen/data/AMOS22')
LITS = Path('/data/zhengquanxin/work/backup/lunwen/data/LiTS/Task03_Liver')
MMWHS = Path('/data/zhengquanxin/work/backup/lunwen/data/MM-WHS')

sys.path.insert(0, str(ROOT))
from image_io import load, write

ORGAN_AMOS = {'spleen':[1],'rkidney':[2],'liver':[6]}
MMWHS_LABEL = {'LV':[500],'LVM':[205],'RV':[600]}
NPZ = {'spleen':'spleen_ge14.npz','liver':'liver_ge14.npz','rkidney':'rkidney_ge14.npz','LV':'LV_ge14.npz','LVM':'LVM_ge14.npz','RV':'RV_ge14.npz'}
CFG = {'AMOS_CT':'amos_ct.json','AMOS_MRI':'amos_mri.json','LiTS':'lits_liver_ct.json','MM-WHS':'mmwhs_mri.json'}

_OFFICIAL = None

def official_row(case_id: str):
    global _OFFICIAL
    if _OFFICIAL is None:
        df = pd.read_csv(RESULTS_CSV)
        _OFFICIAL = {str(r.case_id): r for _, r in df.iterrows()}
    return _OFFICIAL.get(case_id)

def find_amos(oid, kind):
    sub='images' if kind=='image' else 'labels'
    for sp in ('Tr','Va','Ts'):
        p=AMOS/f'{sub}{sp}'/f'{oid}.nii.gz'
        if p.exists(): return p
    raise FileNotFoundError(oid, kind)

def find_lits(oid):
    num=oid.replace('liver_','')
    img=LITS/'imagesTr'/f'liver_{num}.nii.gz'
    lbl=LITS/'labelsTr'/f'liver_{num}.nii.gz'
    if not img.exists():
        img=LITS/'imagesTr'/f'liver_{int(num)}.nii.gz'
        lbl=LITS/'labelsTr'/f'liver_{int(num)}.nii.gz'
    if not img.exists(): raise FileNotFoundError(oid)
    return img,lbl

def align_mask(arr, shape):
    """Align ge* mask from npz to image array shape.

    Critical fix: when shape[0]==shape[2], shape==shape[::-1], so the old
    `if arr.shape==shape: identity` branch incorrectly skipped transpose.
    Official ge14 npz under square outer dims needs transpose(2,1,0).
    """
    arr = np.asarray(arr, bool)
    if arr.shape != shape and arr.shape != tuple(shape[::-1]):
        raise RuntimeError(f'shape {arr.shape} vs {shape}')
    if shape[0] == shape[2]:
        # Forced transpose for square-FOV volumes (MRI axis bug fix)
        return np.transpose(arr, (2, 1, 0))
    if arr.shape == shape:
        return arr
    return np.transpose(arr, (2, 1, 0))

def export_masks(npz, ref, out_dir):
    """Export subset-voted nested masks from new_mbz3 branch keys for T295_COMBO."""
    z=np.load(npz); shape=ref.array.shape; paths={}
    names = NAMED[COMBO]
    acc = None
    for n in names:
        if n not in z.files:
            raise RuntimeError("missing branch %s in %s" % (n, npz))
        m = align_mask(z[n], shape).astype(np.uint8)
        acc = m if acc is None else (acc + m)
    K = len(names)
    arrs = {
        1: (acc >= 1),
        2: (acc >= 2) if K >= 2 else np.zeros(shape, bool),
        3: (acc >= 3) if K >= 3 else np.zeros(shape, bool),
    }
    if not arrs[1].any() or not arrs[2].any() or not arrs[3].any():
        raise RuntimeError("empty ge after subset vote combo=%s sums=%s" % (COMBO, (int(arrs[1].sum()), int(arrs[2].sum()), int(arrs[3].sum()))))
    for name,i in (("ge1",1),("ge2",2),("ge3",3)):
        p=out_dir/("%s.nii.gz" % name)
        write(p, arrs[i].astype(np.uint16), ref)
        paths[name]=p
    p_v2=out_dir/"vote2_subset.nii.gz"
    write(p_v2, arrs[2].astype(np.uint16), ref)
    paths["vote2_official"]=p_v2
    g1,g2,g3=arrs[1],arrs[2],arrs[3]
    if np.any(g3&~g2) or np.any(g2&~g1):
        raise RuntimeError("not nested after subset export combo=%s" % COMBO)
    paths["vols"]=dict(ge1=int(g1.sum()), ge2=int(g2.sum()), ge3=int(g3.sum()),
                       export_axis_fix="square_force_transpose" if shape[0]==shape[2] else "standard",
                       image_shape=list(shape), combo=COMBO, branches=list(names))
    return paths

def run_case(case_id, organ, dataset):
    t0=time.time()
    out=OUT/'runs_882'/case_id
    pred=out/'predictions'
    if (pred/'freeze.json').exists() and (out/'result.json').exists():
        d=json.loads((out/'result.json').read_text())
        if d.get('status')=='ok' and d.get('pack')=='new_mbz3' and d.get('input_coarse')=='Vote2(ge2)':
            return case_id,'ok','cached', float(d.get('wall_seconds') or 0)
    prep=out/'prepared'; prep.mkdir(parents=True, exist_ok=True)
    meta={'case_id':case_id,'organ':organ,'dataset':dataset,
          'method':'v7.1','input_coarse':'subset_Vote2(ge2)',
          'input_ge1':'subset_VoteUnion(ge1)','input_ge2':'subset_Vote2(ge2)','input_ge3':'subset_ge3','combo':COMBO,
          'pack':'new_mbz3','export_ge_fix':'t295u_subset_vote_square_transpose'}
    try:
        score=json.loads((PACK/case_id/'score.json').read_text())
        oid=score['original']; meta['original']=oid
        npz=PACK/case_id/NPZ[organ]
        if not npz.exists():
            cands=list((PACK/case_id).glob('*_ge14.npz'))
            if not cands: raise FileNotFoundError('npz')
            npz=cands[0]
        cfg_name=CFG[dataset]
        if dataset=='LiTS':
            img_p,gt_p=find_lits(oid)
            # Align with new_mbz3 Vote2 scoring: liver parenchyma only
            gt_labels=[1]
        elif dataset in ('AMOS_CT','AMOS_MRI'):
            img_p=find_amos(oid,'image'); gt_p=find_amos(oid,'label'); gt_labels=ORGAN_AMOS[organ]
        elif dataset=='MM-WHS':
            img_p=MMWHS/f'{oid}_image.nii.gz'; gt_p=MMWHS/f'{oid}_label.nii.gz'
            if not img_p.exists(): raise FileNotFoundError(img_p)
            gt_labels=MMWHS_LABEL[organ]
        else:
            raise RuntimeError(dataset)
        meta['gt_labels']=gt_labels
        meta['image']=str(img_p); meta['gt']=str(gt_p); meta['npz']=str(npz)
        cfg=json.loads((ROOT/'configs'/cfg_name).read_text())
        if dataset=='LiTS':
            cfg['max_crop_voxels']=max(int(cfg.get('max_crop_voxels',16_000_000)), 80_000_000)
            cfg['max_graph_voxels']=max(int(cfg.get('max_graph_voxels',1_500_000)), 3_000_000)
        else:
            cfg['max_crop_voxels']=max(int(cfg.get('max_crop_voxels',16_000_000)), 40_000_000)
        (prep/'config.json').write_text(json.dumps(cfg,indent=2))
        vol=load(img_p); paths=export_masks(npz, vol, prep)
        meta['volumes']=paths.get('vols')
        g2=load(paths['ge2']).array>0
        meta['intensity_qa']=dict(slope=vol.info.get('slope'),intercept=vol.info.get('intercept'),
                                  vote2_p50=float(np.median(vol.array[g2])) if g2.any() else None)
        if pred.exists() and not (pred/'freeze.json').exists():
            import shutil
            shutil.rmtree(pred)
        cmd=[sys.executable,str(ROOT/'refine.py'),
             '--image',str(img_p),
             '--ge1',str(paths['ge1']),
             '--ge2',str(paths['ge2']),
             '--ge3',str(paths['ge3']),
             '--config',str(prep/'config.json'),
             '--out',str(pred)]
        env=os.environ.copy(); env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                                          CUDA_VISIBLE_DEVICES='', OPENCV_NUM_THREADS='1', NUMEXPR_NUM_THREADS='2')
        r=subprocess.run(cmd,cwd=str(ROOT),capture_output=True,text=True,env=env)
        (out/'refine_stdout.txt').write_text(r.stdout); (out/'refine_stderr.txt').write_text(r.stderr)
        if r.returncode!=0: raise RuntimeError(r.stderr[-1500:] or r.stdout[-1500:])
        ecmd=[sys.executable,str(ROOT/'evaluate.py'),'--predictions',str(pred),'--gt',str(gt_p),'--gt-labels',*[str(x) for x in gt_labels],'--csv',str(out/'metrics.csv')]
        er=subprocess.run(ecmd,cwd=str(ROOT),capture_output=True,text=True,env=env)
        (out/'eval_stdout.txt').write_text(er.stdout); (out/'eval_stderr.txt').write_text(er.stderr)
        if er.returncode!=0: raise RuntimeError('eval:'+(er.stderr[-1000:] or er.stdout[-1000:]))
        m=pd.read_csv(out/'metrics.csv')
        v2=float(m.loc[m.method=='ge2','dice'].iloc[0])
        meta['vote2_input_dice']=v2
        meta['vote2_hd95']=float(m.loc[m.method=='ge2','hd95_mm'].iloc[0]) if pd.notna(m.loc[m.method=='ge2','hd95_mm'].iloc[0]) else None
        meta['vote2_assd']=float(m.loc[m.method=='ge2','assd_mm'].iloc[0]) if pd.notna(m.loc[m.method=='ge2','assd_mm'].iloc[0]) else None
        for method in ('main_A','aux_B','refined'):
            row=m.loc[m.method==method].iloc[0]
            d=float(row['dice'])
            meta[f'{method}_dice']=d
            meta[f'{method}_hd95']=float(row['hd95_mm']) if pd.notna(row['hd95_mm']) else None
            meta[f'{method}_assd']=float(row['assd_mm']) if pd.notna(row['assd_mm']) else None
            meta[f'{method}_delta_pp_vs_vote2']=(d-v2)*100
            meta[f'{method}_win_vs_vote2']=int(d>v2+1e-12)
            meta[f'{method}_tie_vs_vote2']=int(abs(d-v2)<=1e-12)
        row=official_row(case_id)
        if row is not None:
            if 'ge2_dice' in row.index and pd.notna(row['ge2_dice']):
                meta['official_vote2_dice']=float(row['ge2_dice'])
            if 'ge1_dice' in row.index and pd.notna(row['ge1_dice']):
                meta['official_voteunion_dice']=float(row['ge1_dice'])
            # sanity: exported Vote2 dice vs official (same gt protocol)
            if 'official_vote2_dice' in meta:
                meta['vote2_vs_official_abs_diff']=abs(meta['vote2_input_dice']-meta['official_vote2_dice'])
        wall=time.time()-t0
        meta['status']='ok'; meta['wall_seconds']=wall
        diag=pred/'diagnostics.json'
        if diag.exists():
            try:
                meta['refine_elapsed_seconds']=json.loads(diag.read_text()).get('elapsed_seconds')
            except Exception:
                pass
        (out/'result.json').write_text(json.dumps(meta,indent=2))
        with (OUT/'logs'/'per_case_timing.csv').open('a') as f:
            f.write(f"{case_id},{organ},{dataset},ok,{wall:.3f},{meta.get('refine_elapsed_seconds','')},{meta.get('refined_dice','')},{meta.get('vote2_input_dice','')},{meta.get('official_vote2_dice','')}\n")
        return case_id,'ok',f"ref_vs_V2={meta['refined_delta_pp_vs_vote2']:.3f}", wall
    except Exception as e:
        wall=time.time()-t0
        meta['status']='fail'; meta['error']=str(e); meta['traceback']=traceback.format_exc(); meta['wall_seconds']=wall
        # attach official vote2 if available for later fallback
        try:
            row=official_row(case_id)
            if row is not None and 'ge2_dice' in row.index and pd.notna(row['ge2_dice']):
                meta['official_vote2_dice']=float(row['ge2_dice'])
        except Exception:
            pass
        out.mkdir(parents=True, exist_ok=True)
        (out/'result.json').write_text(json.dumps(meta,indent=2))
        with (OUT/'logs'/'per_case_timing.csv').open('a') as f:
            f.write(f"{case_id},{organ},{dataset},fail,{wall:.3f},,,,\n")
        return case_id,'fail',str(e)[:240], wall

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    (OUT/'tables').mkdir(exist_ok=True)
    (OUT/'runs_882').mkdir(exist_ok=True)
    timing=OUT/'logs'/'per_case_timing.csv'
    if not timing.exists():
        timing.write_text('case_id,organ,dataset,status,wall_seconds,refine_elapsed_seconds,refined_dice,vote2_input_dice,official_vote2_dice\n')
    h=hashlib.md5(RESULTS_CSV.read_bytes()).hexdigest()
    assert h=='614d9341173e0640e998ac66b4200428', h
    h2=hashlib.md5(CSV.read_bytes()).hexdigest()
    assert h2=='16da48dde1c18a89f19c214ddda94ce2', h2
    df=pd.read_csv(CSV)
    assert len(df)==882
    only=os.environ.get('ONLY_CASES','').strip()
    if only:
        want=set(only.split(','))
        df=df[df.case_id.astype(str).isin(want)]
    jobs=[]
    for _,r in df.iterrows():
        jobs.append((str(r.case_id), str(r.organ), str(r.dataset)))
    workers=int(os.environ.get('WORKERS','40'))
    print('N',len(jobs),'workers',workers,'OUT',OUT,'PACK',PACK, flush=True)
    print('INPUT: refine --ge2 = subset Vote2(ge2) combo=%s' % COMBO + '; --ge1=VoteUnion; --ge3=ge3; LiTS gt=[1]; square transpose fix', flush=True)
    ok=fail=0
    walls=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs={ex.submit(run_case,*j):j[0] for j in jobs}
        for fut in as_completed(futs):
            cid=futs[fut]
            try:
                c,st,msg,wall=fut.result()
            except Exception as e:
                fail+=1; print('FAIL',cid,e,flush=True); continue
            walls.append(wall)
            if st=='ok': ok+=1; print('OK',c,msg,f'wall={wall:.1f}s',flush=True)
            else: fail+=1; print('FAIL',c,msg,f'wall={wall:.1f}s',flush=True)
            done=ok+fail
            if done%10==0 or done<=5:
                import statistics as stats
                med=stats.median(walls) if walls else None
                mean=sum(walls)/len(walls) if walls else None
                (OUT/'tables'/'run882_status.json').write_text(json.dumps({
                    'ok':ok,'fail':fail,'done':done,'n':len(jobs),'workers':workers,
                    'wall_mean_s':mean,'wall_median_s':med,
                    'input_coarse':'subset_Vote2(ge2)','pack':'new_mbz3','method':'v7.1',
                    'updated_asia_shanghai':time.strftime('%Y-%m-%d %H:%M:%S'),
                },indent=2))
    (OUT/'tables'/'run882_status.json').write_text(json.dumps({
        'ok':ok,'fail':fail,'done':ok+fail,'n':len(jobs),'workers':workers,
        'wall_mean_s': (sum(walls)/len(walls) if walls else None),
        'wall_median_s': (float(np.median(walls)) if walls else None),
        'input_coarse':'subset_Vote2(ge2)','pack':'new_mbz3','method':'v7.1',
        'updated_asia_shanghai':time.strftime('%Y-%m-%d %H:%M:%S'),
        'finished':True,
    },indent=2))
    print('DONE ok',ok,'fail',fail, flush=True)

if __name__=='__main__':
    main()
