#!/usr/bin/env python3
"""t284u multi-arm ablation batch on new_mbz3 Vote2. Shared features; paper ASSD."""
from __future__ import annotations
import json, os, sys, time, traceback, hashlib, shutil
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
from image_io import load, write, check_grid
from config import Config
from threadpoolctl import threadpool_limits
from refine_ablation import run_all_arms, digest, labels, ARMS, diag_crop_to_slices
from evaluate import metrics
from preprocessing import n4_correct

ORGAN_AMOS = {'spleen':[1],'rkidney':[2],'liver':[6]}
MMWHS_LABEL = {'LV':[500],'LVM':[205],'RV':[600]}
NPZ = {'spleen':'spleen_ge14.npz','liver':'liver_ge14.npz','rkidney':'rkidney_ge14.npz','LV':'LV_ge14.npz','LVM':'LVM_ge14.npz','RV':'RV_ge14.npz'}
CFG = {'AMOS_CT':'amos_ct.json','AMOS_MRI':'amos_mri.json','LiTS':'lits_liver_ct.json','MM-WHS':'mmwhs_mri.json'}
PRIMARY = {'A0':'ge2','A1':'main_A','A2':'aux_B','A3':'refined','A4':'refined','A5':'refined','A5b':'refined','A6':'refined'}

def find_amos(oid, kind):
    sub='images' if kind=='image' else 'labels'
    for sp in ('Tr','Va','Ts'):
        p=AMOS/f'{sub}{sp}'/f'{oid}.nii.gz'
        if p.exists(): return p
    raise FileNotFoundError(oid, kind)

def find_lits(oid):
    num=str(oid).replace('liver_','')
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
    for name,i in (('ge1',1),('ge2',2),('ge3',3)):
        p=out_dir/f'{name}.nii.gz'
        write(p, arrs[i].astype(np.uint16), ref)
        paths[name]=str(p)
    g1,g2,g3=arrs[1],arrs[2],arrs[3]
    if np.any(g3&~g2) or np.any(g2&~g1):
        raise RuntimeError('not nested after export (need M3subseteq M2 subseteq M1)')
    paths['vols']=dict(ge1=int(g1.sum()), ge2=int(g2.sum()), ge3=int(g3.sum()),
                       export_axis_fix='square_force_transpose' if shape[0]==shape[2] else 'standard',
                       image_shape=list(shape))
    return paths

def write_arm_dir(out, image_vol, preds, diag, input_paths, elapsed, arm, cfg_dict):
    out=Path(out)
    if out.exists():
        bak=out.parent/f"{out.name}.bak_{time.strftime('%Y%m%d_%H%M%S')}"
        out.rename(bak)
    out.mkdir(parents=True, exist_ok=True)
    crop = diag_crop_to_slices(diag)
    paths={}
    for name,m in preds.items():
        full=np.zeros(image_vol.array.shape,'u2'); full[crop]=m
        path=out/(name+'.nii.gz'); write(path,full,image_vol); paths[path.name]=digest(path)
    d=dict(diag); d.update(elapsed_seconds=elapsed, arm=arm, config=cfg_dict)
    (out/'diagnostics.json').write_text(json.dumps(d,indent=2,default=float)); paths['diagnostics.json']=digest(out/'diagnostics.json')
    (out/'config.json').write_text(json.dumps(cfg_dict,indent=2))
    code={}
    for p in ROOT.glob('*.py'):
        if p.name in {'refine_ablation.py','refine.py','dual.py','config.py','legacy_support.py','preprocessing.py','image_io.py','evaluate.py','run_ablation_882.py'}:
            code[p.name]=digest(p)
    freeze={'truth_read':False,'arm':arm,
            'inputs':{n:{'path':str(Path(p).resolve()),'sha256':digest(p)} for n,p in input_paths.items()},
            'outputs':paths,'code':code}
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2))
    return paths

def run_case(case_id, organ, dataset, arms=None):
    arms = tuple(arms) if arms else ARMS
    t0=time.time()
    out_root = OUT/'runs_882'/case_id
    rj=out_root/'result.json'
    if rj.exists():
        try:
            prev=json.loads(rj.read_text())
            if prev.get('status')=='ok' and prev.get('pack')=='new_mbz3':
                return case_id,'ok','cached', float(prev.get('wall_seconds') or 0)
        except Exception:
            pass
    out_root.mkdir(parents=True, exist_ok=True)
    meta={'case_id':case_id,'organ':organ,'dataset':dataset,'arms':list(arms),
          'pack':'new_mbz3','input_coarse':'Vote2(ge2)','method':'v7.1_ablation_t284u','status':'init'}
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
            img_p,gt_p=find_lits(oid); gt_labels=[1]
        elif dataset in ('AMOS_CT','AMOS_MRI'):
            img_p=find_amos(oid,'image'); gt_p=find_amos(oid,'label'); gt_labels=ORGAN_AMOS[organ]
        elif dataset=='MM-WHS':
            img_p=MMWHS/f'{oid}_image.nii.gz'; gt_p=MMWHS/f'{oid}_label.nii.gz'
            if not img_p.exists(): raise FileNotFoundError(img_p)
            gt_labels=MMWHS_LABEL[organ]
        else:
            raise RuntimeError(dataset)
        meta['gt_labels']=gt_labels; meta['image']=str(img_p); meta['gt']=str(gt_p); meta['npz']=str(npz)
        cfg=json.loads((ROOT/'configs'/cfg_name).read_text())
        if dataset=='LiTS':
            cfg['max_crop_voxels']=max(int(cfg.get('max_crop_voxels',16_000_000)), 80_000_000)
            cfg['max_graph_voxels']=max(int(cfg.get('max_graph_voxels',1_500_000)), 3_000_000)
        else:
            cfg['max_crop_voxels']=max(int(cfg.get('max_crop_voxels',16_000_000)), 40_000_000)
        cfg['sample_seed']=1701
        prep=out_root/'shared'
        if prep.exists():
            bak=out_root/f"shared.bak_{time.strftime('%Y%m%d_%H%M%S')}"
            prep.rename(bak)
        prep.mkdir(parents=True, exist_ok=True)
        (prep/'config.json').write_text(json.dumps(cfg,indent=2))
        vol=load(img_p); paths=export_masks(npz, vol, prep)
        meta['volumes']=paths.get('vols')
        ge1=load(paths['ge1']); ge2=load(paths['ge2']); ge3=load(paths['ge3'])
        ms=[ge1.array>0, ge2.array>0, ge3.array>0]
        c=Config.load(prep/'config.json')
        a=n4_correct(vol.array,vol) if c.n4 else vol.array
        with threadpool_limits(limits=c.threads):
            arm_results=run_all_arms(a, ms, vol.spacing, c, arms=arms)
        gt=load(gt_p); check_grid(vol, gt); tmask=labels(gt.array, gt_labels)
        input_paths={'image':str(img_p),'ge1':paths['ge1'],'ge2':paths['ge2'],'ge3':paths['ge3'],'npz':str(npz)}
        per_rows=[]; arm_meta={}
        v2=metrics(ge2.array>0, tmask, vol.spacing)
        meta['vote2_dice']=v2['dice']; meta['vote2_hd95']=v2['hd95_mm']; meta['vote2_assd']=v2['assd_mm']
        for arm,(preds,fields,diag,crop) in arm_results.items():
            arm_dir=out_root/arm
            write_arm_dir(arm_dir, vol, preds, diag, input_paths, time.time()-t0, arm, cfg)
            for method in ('ge2','main_A','aux_B','refined'):
                if method not in preds: continue
                full=np.zeros(vol.array.shape,bool); full[crop]=preds[method]
                sc=metrics(full, tmask, vol.spacing)
                per_rows.append({'case_id':case_id,'organ':organ,'dataset':dataset,'modality':('CT' if 'CT' in dataset or dataset=='LiTS' else 'MRI'),
                                 'arm':arm,'method':method,'is_primary':int(method==PRIMARY[arm]), **sc,
                                 'delta_dice_vs_vote2':sc['dice']-v2['dice'],
                                 'selected':diag.get('selected'), 'status':'ok'})
            prim=PRIMARY[arm]
            full=np.zeros(vol.array.shape,bool); full[crop]=preds[prim]
            sc=metrics(full, tmask, vol.spacing)
            am={'status':'ok','primary':prim,'dice':sc['dice'],'hd95_mm':sc['hd95_mm'],'assd_mm':sc['assd_mm'],
                'delta_dice_vs_vote2':sc['dice']-v2['dice'],'selected':diag.get('selected')}
            if arm in ('A3','A4','A6') and isinstance(diag.get('arbitration'), dict):
                arb=dict(diag['arbitration'])
                main_full=np.zeros(vol.array.shape,bool); main_full[crop]=preds['main_A']
                changed = full != main_full
                wrong_before = main_full != tmask
                wrong_after = full != tmask
                arb['correct_repairs']=int((changed & wrong_before & ~wrong_after).sum())
                arb['new_errors']=int((changed & ~wrong_before & wrong_after).sum())
                arb['net_error_reduction']=arb['correct_repairs']-arb['new_errors']
                am['arbitration']=arb
                (arm_dir/'arbitration_diagnostics.json').write_text(json.dumps(arb,indent=2,default=float))
            arm_meta[arm]=am
        meta.update({'status':'ok','arms_meta':arm_meta,'wall_seconds':time.time()-t0})
        pd.DataFrame(per_rows).to_csv(out_root/'per_case_metrics.csv', index=False)
        (out_root/'result.json').write_text(json.dumps(meta,indent=2,default=float))
        a6 = arm_meta.get('A6',{}).get('dice')
        return case_id,'ok',f"A6={a6} dV2={arm_meta.get('A6',{}).get('delta_dice_vs_vote2')}", time.time()-t0
    except Exception as e:
        meta['status']='fail'; meta['error']=str(e); meta['traceback']=traceback.format_exc(); meta['wall_seconds']=time.time()-t0
        # fallback record: use Vote2 metrics if export succeeded
        try:
            if 'vote2_dice' not in meta and (out_root/'shared'/'ge2.nii.gz').exists() and 'gt' in meta:
                g2=load(out_root/'shared'/'ge2.nii.gz'); gt=load(meta['gt']); tmask=labels(gt.array, meta.get('gt_labels'))
                v2=metrics(g2.array>0, tmask, g2.spacing)
                meta['vote2_dice']=v2['dice']; meta['vote2_hd95']=v2['hd95_mm']; meta['vote2_assd']=v2['assd_mm']
                meta['fallback']='vote2_on_failure'
        except Exception:
            pass
        (out_root/'result.json').write_text(json.dumps(meta,indent=2,default=float))
        return case_id,'fail',str(e)[:400], time.time()-t0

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
    arms=tuple(a.strip() for a in os.environ.get('ARMS',','.join(ARMS)).split(',') if a.strip())
    if only:
        want=set(only.split(','))
        df=df[df.case_id.astype(str).isin(want)]
    jobs=[(str(r.case_id), str(r.organ), str(r.dataset), arms) for _,r in df.iterrows()]
    workers=int(os.environ.get('WORKERS','20'))
    print('N',len(jobs),'workers',workers,'arms',arms,'OUT',OUT, flush=True)
    print('NOTE: AMOS-0013 spleen absent from 882 pack; smoke uses closest spleen if requested', flush=True)
    ok=fail=0; walls=[]
    timing=OUT/'logs'/'per_case_timing.csv'
    if not timing.exists():
        timing.write_text('case_id,organ,dataset,status,wall_seconds,msg\n')
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs={ex.submit(run_case,*j):j[0] for j in jobs}
        for fut in as_completed(futs):
            cid=futs[fut]
            try:
                c,st,msg,wall=fut.result()
            except Exception as e:
                fail+=1; print('FAIL',cid,e,flush=True); continue
            walls.append(wall)
            with timing.open('a') as f: f.write(f'{c},{st},{wall:.3f},{msg.replace(",",";")}\n')
            if st=='ok': ok+=1; print('OK',c,msg,f'wall={wall:.1f}s',flush=True)
            else: fail+=1; print('FAIL',c,msg,f'wall={wall:.1f}s',flush=True)
            done=ok+fail
            if done%5==0 or done<=3 or done==len(jobs):
                mean=sum(walls)/len(walls) if walls else None
                remain=len(jobs)-done
                eta=(mean*remain/max(workers,1)) if mean else None
                status={'ok':ok,'fail':fail,'done':done,'n':len(jobs),'workers':workers,'arms':list(arms),
                        'wall_mean_s':mean,'eta_seconds':eta,
                        'updated_asia_shanghai':time.strftime('%Y-%m-%d %H:%M:%S')}
                (OUT/'tables'/'run_status.json').write_text(json.dumps(status,indent=2))
                print('STATUS',status, flush=True)
    print('DONE ok',ok,'fail',fail, flush=True)

if __name__=='__main__':
    main()
