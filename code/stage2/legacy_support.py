"""Blind candidate generation. Only reads CT and three supplied masks. No GT."""
import argparse,gzip,zipfile,struct,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from threadpoolctl import threadpool_limits
from guarded_sdf.core import sdf
ROOT=Path(__file__).resolve().parent

def read_nii(blob):
 b=gzip.decompress(blob);h=b[:352];shape=tuple(struct.unpack_from('<8h',h,40)[1:4]);code=struct.unpack_from('<h',h,70)[0];off=int(struct.unpack_from('<f',h,108)[0]);sp=np.array(struct.unpack_from('<8f',h,76)[1:4]);dt={2:'u1',4:'<i2',512:'<u2',16:'<f4',64:'<f8'}[code];a=np.frombuffer(b,dtype=dt,count=np.prod(shape),offset=off).reshape(shape,order='F');sl,inter=struct.unpack_from('<2f',h,112);assert sl in (0.,1.) and inter==0.;return a,h,sp

def check_geometry(h,r):
 assert h[40:56]==r[40:56] and np.allclose(struct.unpack_from('<8f',h,76)[:4],struct.unpack_from('<8f',r,76)[:4]);assert h[252:254]==r[252:254] and np.allclose(struct.unpack_from('<6f',h,256),struct.unpack_from('<6f',r,256))
 if struct.unpack_from('<h',h,254)[0] and struct.unpack_from('<h',r,254)[0]:assert np.allclose(struct.unpack_from('<12f',h,280),struct.unpack_from('<12f',r,280))
def write_nii(p,h,m):
 hdr=bytearray(h);struct.pack_into('<2h',hdr,70,512,16);struct.pack_into('<3f',hdr,108,352.,1.,0.)
 with gzip.open(p,'wb',compresslevel=5) as f:f.write(hdr);f.write(np.asarray(m,dtype='<u2').tobytes(order='F'))
def surf(m):return m&~nd.binary_erosion(m,structure=nd.generate_binary_structure(3,1),border_value=0)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sm(a,s,sp):return nd.gaussian_filter(a,np.array(s)/sp,mode='nearest')

def graphcut(L,free,base,img,sp,lam=1.,sigma=(30.,30.,30.)):
 if not free.any():return base.copy()
 ids=np.full(free.shape,-1,np.int32);ids[free]=np.arange(free.sum());N=int(free.sum());src=N;sink=N+1
 fg=np.logaddexp(0,-L[free]);bg=np.logaddexp(0,L[free]);rs=[];cs=[];vs=[]
 for ax in range(3):
  a=[slice(None)]*3;b=a.copy();a[ax]=slice(None,-1);b[ax]=slice(1,None);a=tuple(a);b=tuple(b);i,j=ids[a],ids[b];w=lam*(min(sp)/sp[ax])*np.exp(-((img[a]-img[b])/sigma[ax])**2/2)
  both=(i>=0)&(j>=0);rs.extend([i[both],j[both]]);cs.extend([j[both],i[both]]);vs.extend([w[both],w[both]])
  for ii,jj,fixed in [(i,j,base[b]),(j,i,base[a])]:
   ok=(ii>=0)&(jj<0);kk=ii[ok];ww=w[ok];val=fixed[ok];np.add.at(bg,kk[val],ww[val]);np.add.at(fg,kk[~val],ww[~val])
 allid=np.arange(N);rs.extend([np.full(N,src),allid]);cs.extend([allid,np.full(N,sink)]);vs.extend([bg,fg]);cap=coo_matrix((np.maximum(0,np.rint(np.concatenate(vs)*1000)).astype(np.int32),(np.concatenate(rs),np.concatenate(cs))),shape=(N+2,N+2)).tocsr();cap.eliminate_zeros();res=(cap-maximum_flow(cap,src,sink,method='dinic').flow).tocsr();res.data=np.maximum(res.data,0);res.eliminate_zeros();reach=breadth_first_order(res,src,directed=True,return_predecessors=False);f=np.zeros(N+2,bool);f[reach]=True;out=base.copy();out[free]=f[:N];return out
