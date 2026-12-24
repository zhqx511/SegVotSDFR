"""NIfTI I/O with explicit scaling and physical geometry checks.
Native fallback supports single-file, scalar NIfTI-1 (little/big endian).
Optional nibabel handles additional NIfTI variants. No DICOM parsing.
"""
from dataclasses import dataclass
from pathlib import Path
import gzip,struct,math
import numpy as np

@dataclass
class Volume:
    array: np.ndarray
    affine: np.ndarray
    spacing: np.ndarray
    info: dict
    header: bytes|None = None
    endian: str = '<'


def _geometry(a, assume_mm=False):
    a=np.asarray(a,dtype=float)
    sp=np.linalg.norm(a[:3,:3],axis=0)
    if not np.isfinite(a).all() or np.any(sp<=0):raise ValueError('Invalid affine')
    r=a[:3,:3]/sp
    if not np.allclose(r.T@r,np.eye(3),atol=1e-4):raise ValueError('Sheared grid: resample image and masks to one orthogonal grid first')
    return sp


def _native(path, assume_mm=False):
    with (gzip.open(path,'rb') if str(path).endswith('.gz') else open(path,'rb')) as f:
        h=f.read(352)
        if len(h)!=352:raise ValueError('Incomplete NIfTI header')
        e=next((e for e in ('<','>') if struct.unpack_from(e+'i',h,0)[0]==348),None)
        if e is None or h[344:348]!=b'n+1\0':raise ValueError('Native reader supports single-file NIfTI-1 only; install nibabel for other formats')
        dim=struct.unpack_from(e+'8h',h,40)
        if dim[0]!=3 or min(dim[1:4])<1:raise ValueError('Expected scalar 3D NIfTI; select one MRI sequence/frame first')
        shape=dim[1:4];code=struct.unpack_from(e+'h',h,70)[0]
        types={2:'u1',4:'i2',8:'i4',16:'f4',64:'f8',256:'i1',512:'u2',768:'u4',1024:'i8',1280:'u8'}
        if code not in types:raise ValueError(f'Unsupported NIfTI datatype {code}')
        dt=np.dtype(e+types[code]);off=struct.unpack_from(e+'f',h,108)[0]
        if not np.isfinite(off) or off<352 or off!=int(off):raise ValueError('Invalid vox_offset')
        f.seek(int(off));raw=f.read(math.prod(shape)*dt.itemsize)
        if len(raw)!=math.prod(shape)*dt.itemsize:raise ValueError('Truncated NIfTI payload')
    slope,inter=struct.unpack_from(e+'2f',h,112)
    # NIfTI zero/undefined slope: no scaling, intercept ignored.
    if slope==0 or not np.isfinite(slope):slope,inter=1.,0.
    if not np.isfinite(inter):raise ValueError('Invalid active scl_inter')
    a=np.frombuffer(raw,dtype=dt).reshape(shape,order='F')
    if slope!=1 or inter!=0:a=(a.astype(np.float64)*slope+inter).astype(np.float32)
    elif not a.dtype.isnative:a=a.astype(a.dtype.newbyteorder('='))
    pix=struct.unpack_from(e+'8f',h,76);qc,sc=struct.unpack_from(e+'2h',h,252)
    unit=h[123]&7;factor={1:1000.,2:1.,3:.001}.get(unit)
    if factor is None:
        if not assume_mm:raise ValueError('Unknown spatial unit: use --assume-mm only after verifying voxel spacing')
        factor=1.
    q=None;s=None
    if qc>0:
        b,c,d=struct.unpack_from(e+'3f',h,256);a2=1-b*b-c*c-d*d
        if a2<1e-7:
            n=np.sqrt(b*b+c*c+d*d);b,c,d=b/n,c/n,d/n;aa=0.
        else:aa=np.sqrt(a2)
        R=np.array([[aa*aa+b*b-c*c-d*d,2*(b*c-aa*d),2*(b*d+aa*c)],[2*(b*c+aa*d),aa*aa+c*c-b*b-d*d,2*(c*d-aa*b)],[2*(b*d-aa*c),2*(c*d+aa*b),aa*aa+d*d-c*c-b*b]])
        q=np.eye(4);q[:3,:3]=R@np.diag([pix[1],pix[2],pix[3]*(-1 if pix[0]<0 else 1)]);q[:3,3]=struct.unpack_from(e+'3f',h,268)
    if sc>0:s=np.eye(4);s[:3,:]=np.array(struct.unpack_from(e+'12f',h,280)).reshape(3,4)
    if q is None and s is None:raise ValueError('No valid qform/sform: establish registered geometry before inference')
    aff=(s if s is not None else q).copy();aff[:3,:]*=factor
    if s is not None and q is not None and not np.allclose(s[:3]*factor,q[:3]*factor,atol=1e-2,rtol=0):raise ValueError('Conflicting qform and sform')
    sp=_geometry(aff)
    return Volume(a,aff,sp,dict(backend='native_nifti1',slope=float(slope),intercept=float(inter),unit_code=unit,assume_mm=unit not in (1,2,3),dtype=str(dt),qform_code=qc,sform_code=sc),h,e)


def load(path, assume_mm=False, backend='auto'):
    path=Path(path)
    if backend not in ('auto','native','nibabel'):raise ValueError('Unknown I/O backend')
    if backend!='native':
        try:import nibabel as nib
        except ImportError:
            if backend=='nibabel':raise
        else:
            ni=nib.load(str(path));unit=ni.header.get_xyzt_units()[0];factor={'meter':1000.,'mm':1.,'micron':.001}.get(unit)
            if factor is None:
                if not assume_mm:raise ValueError('Unknown spatial unit; explicitly verify and set --assume-mm')
                factor=1.
            if len(ni.shape)!=3:raise ValueError('Select one scalar 3D MRI sequence/frame')
            q,qc=ni.get_qform(coded=True);s,sc=ni.get_sform(coded=True)
            if not qc and not sc:raise ValueError('No valid qform/sform')
            if qc and sc and not np.allclose(q[:3]*factor,s[:3]*factor,atol=1e-2,rtol=0):raise ValueError('Conflicting qform/sform')
            aff=ni.affine.copy();aff[:3]*=factor;sp=_geometry(aff)
            a=ni.get_fdata(dtype=np.float32)
            return Volume(a,aff,sp,dict(backend='nibabel',slope=float(ni.dataobj.slope),intercept=float(ni.dataobj.inter),unit=unit,assume_mm=unit not in ('meter','mm','micron'),dtype=str(ni.get_data_dtype())))
    return _native(path,assume_mm)


def check_grid(a,b):
    if a.array.shape!=b.array.shape or not np.allclose(a.affine,b.affine,atol=1e-2,rtol=0):raise ValueError('Image/mask grid mismatch: register/resample labels with nearest-neighbor before running')


def write(path, arr, ref, dtype='u2', slope=1.,intercept=0.):
    """Write single-file little endian NIfTI-1 with explicit sform in mm.
    slope/intercept arguments for encoding tests only; arr is stored values.
    """
    path=Path(path);a=np.asarray(arr);dt=np.dtype(dtype).newbyteorder('<');codes={'u1':2,'i2':4,'i4':8,'f4':16,'f8':64,'u2':512,'u4':768}
    code=codes[dt.str[1:]]
    if a.ndim!=3 or any(n>32767 for n in a.shape):raise ValueError('NIfTI-1 output dimensions invalid')
    h=bytearray(352);struct.pack_into('<i',h,0,348);struct.pack_into('<8h',h,40,3,*a.shape,1,1,1,1);struct.pack_into('<2h',h,70,code,dt.itemsize*8);struct.pack_into('<8f',h,76,1,*ref.spacing,0,0,0,0);struct.pack_into('<3f',h,108,352.,slope,intercept);h[123]=2;struct.pack_into('<2h',h,252,0,1);struct.pack_into('<12f',h,280,*ref.affine[:3].ravel());h[344:348]=b'n+1\0'
    path.parent.mkdir(parents=True,exist_ok=True)
    with (gzip.open(path,'wb',compresslevel=5) if str(path).endswith('.gz') else open(path,'wb')) as f:f.write(h);f.write(np.asarray(a,dtype=dt).tobytes(order='F'))
