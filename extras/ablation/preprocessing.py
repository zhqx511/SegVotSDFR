"""Intensity normalization and graph-scale estimation; all statistics use initial masks only."""
import numpy as np
from scipy import ndimage as nd
from dual import faces

def n4_correct(image,ref):
    try:import SimpleITK as sitk
    except ImportError as e:raise RuntimeError('Install SimpleITK for optional N4') from e
    a=np.asarray(image,np.float32)
    # N4 estimates multiplicative field on positive tissue, not on the narrow shell.
    valid=np.isfinite(a)&(a>0)
    if valid.sum()<1000:raise ValueError('Insufficient positive tissue for N4')
    low=np.percentile(a[valid],10);valid &= a>=low
    im=sitk.GetImageFromArray(a.transpose(2,1,0));im.SetSpacing(tuple(ref.spacing))
    mask=sitk.GetImageFromArray(valid.transpose(2,1,0).astype('u1'));mask.CopyInformation(im)
    n4=sitk.N4BiasFieldCorrectionImageFilter();n4.SetMaximumNumberOfIterations([50,50,30,20]);shrink=[2]*3
    n4.Execute(sitk.Shrink(im,shrink),sitk.Shrink(mask,shrink))
    return (a/np.exp(sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(im)).transpose(2,1,0))).astype('f4')

def preprocess(I,m1,sp,c):
    I=np.asarray(I,'f4');roi=nd.distance_transform_edt(~m1,sampling=sp)<=c.roi_mm
    if not np.isfinite(I).all():raise ValueError('Nonfinite intensities in inference crop')
    valid=roi & ((I!=0) if c.modality=='MRI' else True)
    if valid.sum()<100:raise ValueError('Insufficient valid ROI voxels')
    v=I[valid];diag={'modality':c.modality,'roi_count':int(valid.sum()),'raw_percentiles':np.percentile(v,[0,1,50,99,100]).tolist()}
    if c.modality=='CT':I=np.clip(I,*c.ct_clip);diag['clip']=list(c.ct_clip)
    elif c.normalization!='none':
        lo,hi=np.percentile(v,c.percentiles)
        if hi<=lo:raise ValueError('Degenerate MRI ROI intensity')
        I=np.clip(I,lo,hi);diag['clip']=[float(lo),float(hi)]
    if c.normalization!='none':
        v=I[valid]
        if c.normalization=='robust':
            center=float(np.median(v));q1,q3=np.percentile(v,[25,75]);scale=float((q3-q1)/1.349)
        else:center=float(v.mean());scale=float(v.std())
        if scale<1e-6:scale=float(v.std())
        if not np.isfinite(scale) or scale<1e-6:raise ValueError('Degenerate intensity normalization')
        I=((I-center)/scale).astype('f4');diag.update(center=center,scale=scale)
    diag['normalization']=c.normalization
    return I,diag

def graph_scales(I,dis,A,sp,c):
    if c.graph_sigma_mode=='fixed':return np.full(3,c.graph_sigma,dtype=float)
    roi=nd.distance_transform_edt(~(dis|A),sampling=sp)<=8
    sig=[]
    for ax in range(3):
        a,b=faces(ax);v=np.abs(I[a]-I[b])[roi[a]&roi[b]];v=v[np.isfinite(v)]
        q=float(np.percentile(v,c.graph_sigma_quantile)) if len(v) else c.graph_sigma_floor
        sig.append(max(c.graph_sigma_floor,q))
    return np.asarray(sig)
