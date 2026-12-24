#!/usr/bin/env python3
"""t284u: 882-case multi-arm ablation for MA-DB-NSC-Guarded-SDF v7.1 on new_mbz3 Vote2.

Arms A0..A6 + A5b. Shared region features per case. Paper ASSD scorer.
ADD-only under /data/zhengquanxin/t284u_v71_ablation_882_20261207/
Does not kill/alter DTEF-42 or other trees. Not test-set tuning.
"""
from __future__ import annotations
import csv, json, os, sys, time, traceback, hashlib, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = Path('/data/zhengquanxin/t284u_v71_ablation_882_20261207')
PACK = Path('/data/zhengquanxin/work/backup/lunwen/src_fuxian/t227u_new_mbz3_tta882_20261201/out/new_mbz3/cases')
RESULTS_CSV = Path('/data/zhengquanxin/work/backup/lunwen/src_fuxian/t227u_new_mbz3_tta882_20261201/out/new_mbz3/results.csv')
CSV = Path('/root/work/backup/lunwen/per_case_nonbladder_882.csv')
AMOS = Path('/data/zhengquanxin/work/backup/lunwen/data/AMOS22')
LITS = Path('/data/zhengquanxin/work/backup/lunwen/data/LiTS/Task03_Liver')
MMWHS = Path('/data/zhengquanxin/work/backup/lunwen/data/MM-WHS')

sys.path.insert(0, str(ROOT))
from image_io import load, write
from config import Config
from threadpoolctl import threadpool_limits
from refine_ablation import run_all_arms, digest, labels, ARMS, diag_crop_to_slices
from evaluate import metrics
from preprocessing import n4_correct

ORGAN_AMOS = {'spleen':[1],'rkidney':[2],'liver':[6]}
MMWHS_LABEL = {'LV':[500],'LVM':[205],'RV':[600]}
NPZ = {'spleen':'spleen_ge14.npz','liver':'liver_ge14.npz','rkidney':'rkidney_ge14.npz','LV':'LV_ge14.npz','LVM':'LVM_ge14.npz','RV':'RV_ge14.npz'}
CFG = {'AMOS_CT':'amos_ct.json','AMOS_MRI':'amos_mri.json','LiTS':'lits_liver_ct.json','MM-WHS':'mmwhs_mri.json'}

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
    arr = np.asarray(arr, bool)
    if arr.shape != shape and arr.shape != tuple(shape[::-1]):
        raise RuntimeError(f'shape {arr.shape} vs {shape}')
    if shape[0] == shape[2]:
        return np.transpose(arr, (2, 1, 0))
    if arr.shape == shape:
        return arr
    return np.transpose(arr, (2, 1, 0))

def export_masks(npz, ref, out_dir):
    z=np.load(npz); shape=ref.array.shape; paths={}; arrs={}
    for i in (1,2,3,4):
        key=f'ge{i}'
        if key not in z.files: continue
        arrs[i]=align_mask(z[key], shape)
    if 1 not in arrs or 2 not in arrs or 3 not in arrs:
        raise RuntimeError(f'npz missing ge1/ge2/ge3; have {sorted(arrs)}')
    # nest check
    if np.any(arrs[3] & ~arrs[2]) or np.any(arrs[2] & ~arrs[1]):
        raise RuntimeError('Nesting violated after export: need M3 subset M2 subset M1')
    for name,i in (('ge1',1),('ge2',2),('ge3',3)):
        p=out_dir/f'{name}.nii.gz'
        write(p, arrs[i].astype('u2'), ref); paths[name]=str(p)
    paths['vols']={'shape':list(shape),'export_axis_fix':('square_force_transpose' if shape[0]==shape[2] else 'standard')}
    return paths

def score_mask(m, t, sp):
    return metrics(np.asarray(m,bool), np.asarray(t,bool), sp)

def write_arm_dir(out, image_vol, preds, diag, input_paths, elapsed, arm, cfg_dict):
    out=Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    crop = diag_crop_to_slices(diag)
    paths={}
    for name,m in preds.items():
        full=np.zeros(image_vol.array.shape,'u2'); full[crop]=m
        path=out/(name+'.nii.gz'); write(path,full,image_vol); paths[path.name]=digest(path)
    d=dict(diag); d.update(elapsed_seconds=elapsed, arm=arm, config=cfg_dict)
    (out/'diagnostics.json').write_text(json.dumps(d,indent=2,default=float)); paths['diagnostics.json']=digest(out/'diagnostics.json')
    (out/'config.json').write_text(json.dumps(cfg_dict,indent=2))
    code={p.name:digest(p) for p in ROOT.glob('*.py') if p.name.startswith(('refine','dual','config','legacy','preproc','image','merge')) or p.name in {'refine_ablation.py','dual.py','config.py','legacy_support.py','preprocessing.py','image_io.py'}}
    freeze={'truth_read':False,'arm':arm,'inputs':{n:{'path':str(Path(p).resolve()),'sha256':digest(p)} for n,p in input_paths.items()},'outputs':paths,'code':code}
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2))
    return paths

def run_case(case_id, organ, dataset, arms=None):
    arms = tuple(arms) if arms else ARMS
    t0=time.time()
    out_root = OUT/'runs_882'/case_id
    out_root.mkdir(parents=True, exist_ok=True)
    meta={'case_id':case_id,'organ':organ,'dataset':dataset,'arms':list(arms),'status':'init'}
    try:
        # parse original id
        # case_id like amos_ct_0011_spleen / liver_XX / mmwhs...
        oid=None
        if dataset in ('AMOS_CT','AMOS_MRI'):
            # amos_ct_0011_spleen -> amos_0011
            parts=case_id.split('_')
            oid=f'amos_{parts[2]}'
            img_p=find_amos(oid,'image'); gt_p=find_amos(oid,'label'); gt_labels=ORGAN_AMOS[organ]
        elif dataset=='LiTS':
            # liver_0 style in case_id?
            # from csv: typically liver_XX or lits...
            oid=case_id.split('_'+organ)[0] if case_id.endswith('_'+organ) else case_id
            # results use like lits_liver_XXX or liver_XXX
            if case_id.startswith('liver_'):
                oid=case_id  # liver_123
                # organ is liver
                num=case_id.replace('liver_','')
                oid=f'liver_{num}'
            else:
                # e.g. something else
                oid=case_id.rsplit('_',1)[0]
            img_p,gt_p=find_lits(oid if oid.startswith('liver_') else case_id.split('_')[-2] if False else oid)
            # fix LiTS oid from case_id patterns used in 882 list
            gt_labels=[1]
        elif dataset=='MM-WHS':
            # mmwhs_ct_xxx_LV etc
            oid='_'.join(case_id.split('_')[:3]) if False else case_id.rsplit('_',1)[0]
            # actual files: {oid}_image.nii.gz — inspect from prior
            img_p=MMWHS/f'{oid}_image.nii.gz'; gt_p=MMWHS/f'{oid}_label.nii.gz'
            if not img_p.exists():
                # try original field later
                pass
            gt_labels=MMWHS_LABEL[organ]
        else:
            raise RuntimeError(dataset)

        cfg_name=CFG[dataset]
        cfg=json.loads((ROOT/'configs'/cfg_name).read_text())
        if dataset=='LiTS':
            cfg['max_crop_voxels']=max(int(cfg.get('max_crop_voxels',16_000_000)), 80_000_000)
            cfg['max_graph_voxels']=max(int(cfg.get('max_graph_voxels',1_500_000)), 3_000_000)
        else:
            cfg['max_crop_voxels']=max(int(cfg.get('max_crop_voxels',16_000_000)), 40_000_000)
        cfg['sample_seed']=1701
        assert tuple(cfg['prior_weights']) in {(0.25,0.5,0.25),[0.25,0.5,0.25]} or list(cfg['prior_weights'])==[0.25,0.5,0.25]

        npz=PACK/case_id/NPZ[organ]
        if not npz.exists():
            cands=list((PACK/case_id).glob('*_ge14.npz'))
            if not cands: raise FileNotFoundError(npz)
            npz=cands[0]

        # Fix LiTS / MM-WHS paths using official results row if needed
        rowmap = getattr(run_case, '_row', None)

        prep=out_root/'shared'; 
        if prep.exists(): shutil.rmtree(prep)
        prep.mkdir(parents=True, exist_ok=True)
        (prep/'config.json').write_text(json.dumps(cfg,indent=2))

        # Resolve image/gt more carefully using results.csv originals
        import pandas as _pd
        if not hasattr(run_case, '_official'):
            run_case._official = _pd.read_csv(RESULTS_CSV)
            run_case._official_map = {str(r.case_id): r for _,r in run_case._official.iterrows()}
        orow = run_case._official_map.get(case_id)
        if orow is not None and 'original' in orow.index and _pd.notna(orow['original']):
            oid = str(orow['original'])
            if dataset in ('AMOS_CT','AMOS_MRI'):
                img_p=find_amos(oid,'image'); gt_p=find_amos(oid,'label')
            elif dataset=='LiTS':
                img_p,gt_p=find_lits(oid if oid.startswith('liver') else f'liver_{oid}')
            elif dataset=='MM-WHS':
                img_p=MMWHS/f'{oid}_image.nii.gz'; gt_p=MMWHS/f'{oid}_label.nii.gz'
                if not img_p.exists():
                    # try without prefix tricks
                    for cand in MMWHS.glob(f'*{oid}*_image.nii.gz'):
                        img_p=cand; gt_p=Path(str(cand).replace('_image','_label')); break

        vol=load(img_p)
        paths=export_masks(npz, vol, prep)
        ge1=load(paths['ge1']); ge2=load(paths['ge2']); ge3=load(paths['ge3'])
        ms=[ge1.array>0, ge2.array>0, ge3.array>0]
        c=Config.from_dict(cfg)
        a=n4_correct(vol.array,vol) if c.n4 else vol.array
        with threadpool_limits(limits=c.threads):
            arm_results=run_all_arms(a, ms, vol.spacing, c, arms=arms)

        gt=load(gt_p); 
        from image_io import check_grid
        check_grid(vol, gt)
        tmask=labels(gt.array, gt_labels)

        input_paths={'image':str(img_p),'ge1':paths['ge1'],'ge2':paths['ge2'],'ge3':paths['ge3'],'npz':str(npz)}
        per_rows=[]
        arm_meta={}
        for arm,(preds,fields,diag,crop) in arm_results.items():
            arm_dir=out_root/arm
            write_arm_dir(arm_dir, vol, preds, diag, input_paths, time.time()-t0, arm, cfg)
            # score all present methods in this arm dir
            for method in ('ge2','main_A','aux_B','refined'):
                if method not in preds: continue
                full=np.zeros(vol.array.shape,bool); full[crop]=preds[method]
                sc=score_mask(full, tmask, vol.spacing)
                row={'case_id':case_id,'organ':organ,'dataset':dataset,'arm':arm,'method':method, **sc}
                # primary output for arm
                primary = {'A0':'ge2','A1':'main_A','A2':'aux_B','A3':'refined','A4':'refined','A5':'refined','A5b':'refined','A6':'refined'}[arm]
                row['is_primary']=int(method==primary)
                per_rows.append(row)
            # save primary metrics shortcut
            prim={'A0':'ge2','A1':'main_A','A2':'aux_B','A3':'refined','A4':'refined','A5':'refined','A5b':'refined','A6':'refined'}[arm]
            full=np.zeros(vol.array.shape,bool); full[crop]=preds[prim]
            sc=score_mask(full, tmask, vol.spacing)
            arm_meta[arm]={'status':'ok','primary':prim,'dice':sc['dice'],'hd95_mm':sc['hd95_mm'],'assd_mm':sc['assd_mm'],
                           'selected':diag.get('selected'),'fallback':('fallback' in str(diag.get('selected','')).lower())}
            # arbitration extras for A3/A6
            if arm in ('A3','A6') and isinstance(diag.get('arbitration'), dict):
                arb=dict(diag['arbitration'])
                # correct-repair / new-error vs GT (evaluation only)
                main_full=np.zeros(vol.array.shape,bool); main_full[crop]=preds['main_A']
                final_full=full
                wrong_before = main_full != tmask
                wrong_after = final_full != tmask
                changed = final_full != main_full
                arb['correct_repairs']=int((changed & wrong_before & ~wrong_after).sum())
                arb['new_errors']=int((changed & ~wrong_before & wrong_after).sum())
                arb['net_error_reduction']=arb['correct_repairs']-arb['new_errors']
                arm_meta[arm]['arbitration']=arb
                (arm_dir/'arbitration_diagnostics.json').write_text(json.dumps(arb,indent=2,default=float))

        # Vote2 baseline dice for deltas
        v2=score_mask(ge2.array>0, tmask, vol.spacing)
        meta.update({'status':'ok','vote2_dice':v2['dice'],'vote2_hd95':v2['hd95_mm'],'vote2_assd':v2['assd_mm'],
                     'arms_meta':arm_meta,'wall_seconds':time.time()-t0,'image':str(img_p),'gt':str(gt_p),
                     'gt_labels':gt_labels,'npz':str(npz),'oid':oid})
        pd.DataFrame(per_rows).to_csv(out_root/'per_case_metrics.csv', index=False)
        (out_root/'result.json').write_text(json.dumps(meta,indent=2,default=float))
        return case_id,'ok',f"A6={arm_meta.get('A6',{}).get('dice')}", time.time()-t0
    except Exception as e:
        meta['status']='fail'; meta['error']=str(e); meta['traceback']=traceback.format_exc(); meta['wall_seconds']=time.time()-t0
        (out_root/'result.json').write_text(json.dumps(meta,indent=2,default=float))
        return case_id,'fail',str(e)[:300], time.time()-t0

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    (OUT/'tables').mkdir(exist_ok=True)
    h=hashlib.md5(RESULTS_CSV.read_bytes()).hexdigest()
    assert h=='614d9341173e0640e998ac66b4200428', h
    h2=hashlib.md5(CSV.read_bytes()).hexdigest()
    assert h2=='16da48dde1c18a89f19c214ddda94ce2', h2
    df=pd.read_csv(CSV); assert len(df)==882
    only=os.environ.get('ONLY_CASES','').strip()
    arms=os.environ.get('ARMS',','.join(ARMS)).strip().split(',')
    if only:
        want=set(only.split(','))
        df=df[df.case_id.astype(str).isin(want)]
    jobs=[(str(r.case_id), str(r.organ), str(r.dataset), arms) for _,r in df.iterrows()]
    workers=int(os.environ.get('WORKERS','24'))
    print('N',len(jobs),'workers',workers,'arms',arms,'OUT',OUT, flush=True)
    ok=fail=0; walls=[]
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
            if done%5==0 or done<=3 or done==len(jobs):
                mean=sum(walls)/len(walls) if walls else None
                remain=len(jobs)-done
                eta = (mean*remain/max(workers,1)) if mean else None
                status={'ok':ok,'fail':fail,'done':done,'n':len(jobs),'workers':workers,'arms':arms,
                        'wall_mean_s':mean,'eta_seconds':eta,
                        'updated_asia_shanghai':time.strftime('%Y-%m-%d %H:%M:%S')}
                (OUT/'tables'/'run_status.json').write_text(json.dumps(status,indent=2))
                print('STATUS',status, flush=True)
    print('DONE ok',ok,'fail',fail, flush=True)

if __name__=='__main__':
    main()
