"""Liver-like geometry/lesion engineering fixture. Not a real LiTS or MRI scan."""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from image_io import Volume,write

def make(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    shape=(100,96,70);sp=np.array([1.,1.1,1.8]);x,y,z=np.indices(shape,dtype='f4');u=(x-50)/31;v=(y-48)/26;w=(z-35)/22
    r=np.sqrt(u*u+(v+.13*u*u)**2+w*w);r+=.045*np.sin(5*u)*np.sin(4*v)*np.cos(4*w)
    support=np.clip((u+.4)*2.5,0,1);truth=r<=1;initial=r<=1+.13*support;outer=r<=1+.22*support;inner=r<=1-.11*support
    lesion=((x-57)/8)**2+((y-45)/7)**2+((z-33)/6)**2<=1
    lesion &= inner
    rng=np.random.default_rng(501);n=rng.normal(0,7,shape).astype('f4');fraction=1/(1+np.exp(np.clip((r-1)*28,-60,60)))
    ct=(12+85*fraction+18*np.sin(y/12)*fraction-55*lesion+n).astype('f4')
    mr=((150+320*fraction-170*lesion+35*np.sin(y/12)*fraction)*(.8+.35*x/shape[0])+n*2).astype('f4')
    ref=Volume(ct,np.diag([*sp,1]),sp,{})
    for name,m in [('ge1',outer),('ge2',initial),('ge3',inner),('reference',truth)]:
        a=m.astype('u2');a[lesion]=2;write(out/(name+'.nii.gz'),a,ref)
    write(out/'ct.nii.gz',ct,ref,dtype='f4');write(out/'mr.nii.gz',mr,ref,dtype='f4')
if __name__=='__main__':make(sys.argv[1])
