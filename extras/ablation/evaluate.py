"""Offline evaluation for t284u ablation: paper ASSD, merged HD95, empty surfaces stay None."""
import argparse,json,csv
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from image_io import load,check_grid
from legacy_support import surf
from refine import digest,labels

def metrics(m,t,sp):
    inter=int((m&t).sum());n=int(m.sum());g=int(t.sum());den=n+g
    d={'dice':2*inter/den if den else 1.,'precision':inter/n if n else None,'recall':inter/g if g else None,'pred_voxels':n,'gt_voxels':g}
    if not n or not g:
        # Stage-I locked empty-surface protocol: leave distances undefined (None), never fill 0.
        return dict(d,assd_mm=None,hd95_mm=None,hd95_max_directed_mm=None,hdmax_mm=None,sd2=None,
                    assd_pooled_mm=None,note='empty_surface_undefined')
    union=m|t;sl=[]
    for i in range(3):
        q=np.flatnonzero(np.any(union,axis=tuple(j for j in range(3) if j!=i)));sl.append(slice(max(0,int(q[0])-2),min(m.shape[i],int(q[-1])+3)))
    sl=tuple(sl);a,b=surf(m[sl]),surf(t[sl])
    if not a.any() or not b.any():
        return dict(d,assd_mm=None,hd95_mm=None,hd95_max_directed_mm=None,hdmax_mm=None,sd2=None,
                    assd_pooled_mm=None,note='empty_surface_undefined')
    dp=nd.distance_transform_edt(~b,sampling=sp)[a]
    dq=nd.distance_transform_edt(~a,sampling=sp)[b]
    ds=np.r_[dp,dq]
    # Paper ASSD = 0.5*(mean(pred->GT)+mean(GT->pred)); keep pooled for audit only.
    assd=0.5*(float(dp.mean())+float(dq.mean()))
    return dict(d,
                assd_mm=assd,
                assd_pooled_mm=float(ds.mean()),
                hd95_mm=float(np.percentile(ds,95)),
                hd95_max_directed_mm=float(max(np.percentile(dp,95),np.percentile(dq,95))),
                hdmax_mm=float(ds.max()),
                sd2=float(np.mean(ds<=2)))

def verify(out):
    f=json.loads((out/'freeze.json').read_text())
    if f['truth_read'] is not False:raise ValueError('Unexpected freeze state')
    for n,h in f['outputs'].items():
        if digest(out/n)!=h:raise ValueError(f'Changed output {n}')
    # code hash check optional if code_hash_skip
    if not f.get('skip_code_hash'):
        for n,h in f['code'].items():
            p=Path(__file__).parent/n
            if p.exists() and digest(p)!=h:raise ValueError(f'Changed inference source {n}')
    for n,v in f['inputs'].items():
        if digest(v['path'])!=v['sha256']:raise ValueError(f'Changed input {n}')
    return f

def main(args):
    out=Path(args.predictions);verify(out)
    base=load(out/'ge2.nii.gz',args.assume_mm,args.backend);truth=load(args.gt,args.assume_mm,args.backend);check_grid(base,truth);t=labels(truth.array,args.gt_labels);b=base.array>0;err=b!=t;rows=[]
    names=args.methods if args.methods else ['ge2','main_A','aux_B','refined']
    for name in names:
        pth=out/(name+'.nii.gz')
        if not pth.exists():
            continue
        p=load(pth,args.assume_mm,args.backend);check_grid(p,truth);m=p.array>0
        row={'method':name,**metrics(m,t,p.spacing),'fixed_vs_ge2':int((err&(m==t)).sum()),'new_vs_ge2':int((~err&(m!=t)).sum())};rows.append(row)
    dest=Path(args.csv);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(rows,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--predictions',required=True);p.add_argument('--gt',required=True);p.add_argument('--gt-labels',nargs='+',type=int);p.add_argument('--csv',required=True);p.add_argument('--methods',nargs='+');p.add_argument('--assume-mm',action='store_true');p.add_argument('--backend',choices=['auto','native','nibabel'],default='auto');main(p.parse_args())
