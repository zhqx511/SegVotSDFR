#!/usr/bin/env python3
"""Stage II batch driver: export Stage I votes and refine the 882 cases.

Uses new_mbz3 Vote2 (ge2) as the coarse input.

Fixes vs prior trees:
  - PACK = new_mbz3 (not new_mbz2); refine --ge2 = pack Vote2 (ge2), NOT VoteUnion
  - export_ge: when shape[0]==shape[2] (square FOV), force transpose(2,1,0)
    even if arr.shape==shape (because shape==shape[::-1] makes identity wrong)
  - LiTS gt_labels = [1] only (liver parenchyma; align new_mbz3 Vote2 scoring)
  - LiTS max_crop_voxels=80e6, max_graph_voxels=3e6 (raise MemoryError budget)
  - Other datasets max_crop_voxels at least 40e6
CPU only. Writes only under the Stage II output root.
"""
from __future__ import annotations
# Paper mapping: Stage II - Sec. 3.4 batch driver: exports Stage I ge1/ge2/ge3 from
# <organ>_ge14.npz, runs refine.py per case (coarse input = Vote2/ge2) and evaluate.py.
# Upstream file: code/stage2/run_882_batch.py.
#
# Paths (command-line option > environment variable > repository default):
#   --out          SEGVOT_STAGE2_OUT     <repo>/outputs/stage2_v71_new_mbz3_vote2
#   --pack         SEGVOT_STAGE1_CASES   <repo>/outputs/stage1_new_mbz3_with_tta/new_mbz3/cases
#   --results-csv  SEGVOT_STAGE1_RESULTS <repo>/outputs/stage1_new_mbz3_with_tta/new_mbz3/results.csv
#   --case-list    SEGVOT_CASE_LIST      <repo>/inputs/lists/per_case_nonbladder_882.csv
#   --raw-root     REPRO_RAW_ROOT / SEGVOT_RAW_ROOT   <repo>/data
#                  (expects AMOS22/, LiTS/Task03_Liver/, MM-WHS/ under the raw root)
#   --workers      WORKERS (default 40)      --only-cases ONLY_CASES (comma list)
#   --skip-input-md5-check  SEGVOT_SKIP_INPUT_MD5=1 : skip the upstream md5 checks of
#                  results.csv / case list (needed only when the Stage I results.csv
#                  was regenerated; the 882-row count check always stays).
import argparse, csv, json, os, subprocess, sys, time, traceback, hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parents[1]


def _env_path(*names, default):
    for n in names:
        v = os.environ.get(n)
        if v:
            return Path(v)
    return Path(default)


def _raw_root_default():
    return _env_path('REPRO_RAW_ROOT', 'SEGVOT_RAW_ROOT', default=PKG / 'data')


STAGE1_OUT = _env_path('SEGVOT_STAGE1_OUT', default=PKG / 'outputs' / 'stage1_new_mbz3_with_tta')
OUT = _env_path('SEGVOT_STAGE2_OUT', default=PKG / 'outputs' / 'stage2_v71_new_mbz3_vote2')
PACK = _env_path('SEGVOT_STAGE1_CASES', default=STAGE1_OUT / 'new_mbz3' / 'cases')
RESULTS_CSV = _env_path('SEGVOT_STAGE1_RESULTS', default=STAGE1_OUT / 'new_mbz3' / 'results.csv')
CSV = _env_path('SEGVOT_CASE_LIST', default=PKG / 'inputs' / 'lists' / 'per_case_nonbladder_882.csv')
RAW_ROOT = _raw_root_default()
AMOS = RAW_ROOT / 'AMOS22'
LITS = RAW_ROOT / 'LiTS' / 'Task03_Liver'
MMWHS = RAW_ROOT / 'MM-WHS'
SKIP_MD5 = os.environ.get('SEGVOT_SKIP_INPUT_MD5', '') == '1'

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
    """Export nested masks: ge1=VoteUnion, ge2=Vote2, ge3=ge3 (all from new_mbz3)."""
    z=np.load(npz); shape=ref.array.shape; paths={}; arrs={}
    for i in (1,2,3,4):
        key=f'ge{i}'
        if key not in z.files:
            continue
        arrs[i]=align_mask(z[key], shape)
    if 1 not in arrs or 2 not in arrs or 3 not in arrs:
        raise RuntimeError(f'npz missing ge1/ge2/ge3; have {sorted(arrs)}')
    for name,i in (('ge1',1),('ge2',2),('ge3',3)):
        p=out_dir/f'{name}.nii.gz'
        write(p, arrs[i].astype(np.uint16), ref)
        paths[name]=p
    # bookkeeping copy
    p_v2=out_dir/'vote2_official.nii.gz'
    write(p_v2, arrs[2].astype(np.uint16), ref)
    paths['vote2_official']=p_v2
    g1,g2,g3=arrs[1],arrs[2],arrs[3]
    if np.any(g3&~g2) or np.any(g2&~g1):
        raise RuntimeError('not nested after export (Vote2 as ge2)')
    paths['vols']=dict(ge1=int(g1.sum()), ge2=int(g2.sum()), ge3=int(g3.sum()),
                       export_axis_fix='square_force_transpose' if shape[0]==shape[2] else 'standard',
                       image_shape=list(shape))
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
          'method':'v7.1','input_coarse':'Vote2(ge2)',
          'input_ge1':'VoteUnion(ge1)','input_ge2':'Vote2(ge2)','input_ge3':'official_ge3',
          'pack':'new_mbz3','export_ge_fix':'t279u_square_transpose'}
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

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Stage II batch: refine + evaluate every case of the 882 list from Stage I outputs.')
    ap.add_argument('--out', type=Path, default=None, help=f'Stage II output root (default {OUT})')
    ap.add_argument('--pack', type=Path, default=None, help=f'Stage I cases directory with <case_id>/score.json and *_ge14.npz (default {PACK})')
    ap.add_argument('--results-csv', type=Path, default=None, help=f'Stage I results.csv (default {RESULTS_CSV})')
    ap.add_argument('--case-list', type=Path, default=None, help=f'882 case list CSV (default {CSV})')
    ap.add_argument('--raw-root', type=Path, default=None, help=f'raw image root containing AMOS22/, LiTS/Task03_Liver/, MM-WHS/ (default {RAW_ROOT})')
    ap.add_argument('--workers', type=int, default=None, help='process pool size (default env WORKERS or 40)')
    ap.add_argument('--only-cases', default=None, help='comma-separated case_id subset (default env ONLY_CASES)')
    ap.add_argument('--skip-input-md5-check', action='store_true', help='skip md5 checks of results.csv and the case list')
    return ap.parse_args(argv)


def apply_args(a):
    """Apply CLI overrides to module globals and export them so pool workers see them."""
    global OUT, PACK, RESULTS_CSV, CSV, RAW_ROOT, AMOS, LITS, MMWHS, SKIP_MD5
    if a.out is not None: OUT = a.out
    if a.pack is not None: PACK = a.pack
    if a.results_csv is not None: RESULTS_CSV = a.results_csv
    if a.case_list is not None: CSV = a.case_list
    if a.raw_root is not None:
        RAW_ROOT = a.raw_root
        AMOS = RAW_ROOT / 'AMOS22'; LITS = RAW_ROOT / 'LiTS' / 'Task03_Liver'; MMWHS = RAW_ROOT / 'MM-WHS'
    if a.skip_input_md5_check: SKIP_MD5 = True
    if a.workers is not None: os.environ['WORKERS'] = str(a.workers)
    if a.only_cases is not None: os.environ['ONLY_CASES'] = a.only_cases
    os.environ['SEGVOT_STAGE2_OUT'] = str(OUT)
    os.environ['SEGVOT_STAGE1_CASES'] = str(PACK)
    os.environ['SEGVOT_STAGE1_RESULTS'] = str(RESULTS_CSV)
    os.environ['SEGVOT_CASE_LIST'] = str(CSV)
    os.environ['REPRO_RAW_ROOT'] = str(RAW_ROOT)
    if SKIP_MD5: os.environ['SEGVOT_SKIP_INPUT_MD5'] = '1'


def main(argv=None):
    apply_args(parse_args(argv))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    (OUT/'tables').mkdir(exist_ok=True)
    (OUT/'runs_882').mkdir(exist_ok=True)
    timing=OUT/'logs'/'per_case_timing.csv'
    if not timing.exists():
        timing.write_text('case_id,organ,dataset,status,wall_seconds,refine_elapsed_seconds,refined_dice,vote2_input_dice,official_vote2_dice\n')
    if SKIP_MD5:
        print('WARNING: input md5 checks skipped (--skip-input-md5-check / SEGVOT_SKIP_INPUT_MD5=1)', flush=True)
    else:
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
    print('INPUT: refine --ge2 = Vote2(ge2); --ge1=VoteUnion; --ge3=ge3; LiTS gt=[1]; square transpose fix', flush=True)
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
                    'input_coarse':'Vote2(ge2)','pack':'new_mbz3','method':'v7.1',
                    'updated_asia_shanghai':time.strftime('%Y-%m-%d %H:%M:%S'),
                },indent=2))
    (OUT/'tables'/'run882_status.json').write_text(json.dumps({
        'ok':ok,'fail':fail,'done':ok+fail,'n':len(jobs),'workers':workers,
        'wall_mean_s': (sum(walls)/len(walls) if walls else None),
        'wall_median_s': (float(np.median(walls)) if walls else None),
        'input_coarse':'Vote2(ge2)','pack':'new_mbz3','method':'v7.1',
        'updated_asia_shanghai':time.strftime('%Y-%m-%d %H:%M:%S'),
        'finished':True,
    },indent=2))
    print('DONE ok',ok,'fail',fail, flush=True)

if __name__=='__main__':
    main()
