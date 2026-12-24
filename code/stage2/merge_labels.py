"""Merge independently refined single-label organs only if no conflicts.
Does not perform joint multi-organ optimization or modify any frozen prediction.
"""
import argparse,json
import numpy as np
from pathlib import Path
from image_io import load,write,check_grid

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ge2',required=True);p.add_argument('--organ',action='append',required=True,help='LABEL=refined.nii.gz (repeat for each label)');p.add_argument('--out',required=True);p.add_argument('--assume-mm',action='store_true');a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    ref=load(a.ge2,a.assume_mm);raw=ref.array
    if np.any(raw<0) or not np.isfinite(raw).all() or np.any(raw!=np.rint(raw)) or raw.max()>65535:raise ValueError('Expected uint16-compatible nonnegative label map')
    items={}
    for spec in a.organ:
        lab,path=spec.split('=',1);lab=int(lab)
        if not 1<=lab<=65535 or lab in items:raise ValueError('Invalid/duplicate label')
        v=load(path,a.assume_mm);check_grid(ref,v)
        if not np.all((v.array==0)|(v.array==1)):raise ValueError('Expected binary refined mask')
        items[lab]=v.array>0
    out=raw.astype('u2').copy();out[np.isin(out,list(items))]=0
    conflicts={}
    for lab,m in items.items():
        count=int((m&(out!=0)).sum())
        if count:conflicts[str(lab)]=count
        out[m]=lab
    if conflicts:raise ValueError('Label overlap, merge refused: '+json.dumps(conflicts))
    write(a.out,out,ref)
    print('Merged only non-overlapping single-label masks. Re-evaluate merged segmentation independently.')
if __name__=='__main__':main()
